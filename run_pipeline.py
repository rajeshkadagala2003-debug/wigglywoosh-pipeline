import argparse
import os
import json
import cv2
import numpy as np
import pandas as pd

def process_video(video_path):
    """
    This function opens the video and looks at it frame by frame.
    Instead of using heavy AI that makes your laptop slow, it uses 'motion detection'.
    It subtracts the previous frame from the current frame. If a lot of pixels 
    changed color, it means something is moving!
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file {video_path}")
        return {}

    # Find out how many frames are in 1 second of this video
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0:
        fps = 30.0

    # The company wants us to check the dog 2 times per second (every 500 milliseconds)
    check_every_x_frames = int(fps / 2)
    video_predictions = {}
    
    ret, prev_frame = cap.read()
    if not ret:
        return {}
        
    # Convert image to Black & White (Grayscale) and blur it slightly. 
    # This removes background fuzz and makes motion detection cleaner!
    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    prev_gray = cv2.GaussianBlur(prev_gray, (21, 21), 0)
    
    frame_idx = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break # Video has ended
            
        frame_idx += 1
        
        # Is it time to check? (Every 500ms)
        if frame_idx % check_every_x_frames == 0:
            timestamp_ms = int((frame_idx / fps) * 1000)
            
            # Convert current frame to gray and blur it
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (21, 21), 0)
            
            # Subtract old frame from new frame to see what changed
            frame_difference = cv2.absdiff(prev_gray, gray)
            _, threshold_image = cv2.threshold(frame_difference, 25, 255, cv2.THRESH_BINARY)
            
            # Count what percentage of the screen moved
            movement_percentage = (np.sum(threshold_image == 255) / threshold_image.size) * 100
            
            # If more than 1% of the screen changed, the dog is probably active!
            if movement_percentage > 1.0:
                activity = "Active"
                # Give a confidence score between 0.5 and 1.0 based on how much motion there is
                confidence = min(0.5 + (movement_percentage / 15.0), 1.0)
            else:
                activity = "Static"
                confidence = min(0.5 + ((1.0 - movement_percentage) * 0.5), 1.0)
                
            # Save our guess for this specific millisecond
            video_predictions[timestamp_ms] = {
                "video_activity": activity,
                "video_confidence": round(confidence, 2)
            }
            
            # Remember this frame as the old one for the next check
            prev_gray = gray
            
    cap.release()
    return video_predictions

def fuse_sensors(csv_path, video_predictions):
    """
    This function reads the collar IMU data and merges it with our video guesses.
    If the video got it wrong (e.g. camera obstruction), the collar will fix it!
    """
    # Open the Excel-like spreadsheet of collar data
    df = pd.read_csv(csv_path)
    
    # Calculate how hard the collar is shaking using a math formula (Euclidean Magnitude)
    # It takes the acceleration in all directions (X, Y, Z) and combines them
    df['shake_force'] = np.sqrt(df['accel_x']**2 + df['accel_y']**2 + df['accel_z']**2)
    
    # Normal gravity baseline when completely still is around 1.0. Let's see how much it deviates!
    normal_gravity = df['shake_force'].median()
    df['movement_deviation'] = (df['shake_force'] - normal_gravity).abs()
    
    final_timeline = []
    
    # Loop through each time point we checked in the video
    for ts_ms, v_data in sorted(video_predictions.items()):
        
        # Look at the collar data around this exact time (+/- 250 milliseconds window)
        time_window = df[(df['timestamp_ms'] >= ts_ms - 250) & (df['timestamp_ms'] <= ts_ms + 250)]
        
        if not time_window.empty:
            max_shake = time_window['movement_deviation'].max()
        else:
            max_shake = 0.0
            
        final_activity = v_data['video_activity']
        final_confidence = v_data['video_confidence']
        
        # ---- SENSOR FUSION CRITICAL RULE ----
        # If the collar is shaking hard (above 0.5) but the video said the dog was "Static"...
        # It means the camera is likely obstructed! Let's override it to "Active".
        if max_shake > 0.50:
            if v_data['video_activity'] == "Static":
                final_activity = "Active"
                final_confidence = 0.85 # High confidence because the collar sensor doesn't lie!
                
        # Save this final polished data point
        final_timeline.append({
            "timestamp_ms": ts_ms,
            "activity": final_activity,
            "confidence": final_confidence
        })
        
    return final_timeline

def main():
    # Setup terminal inputs so the user can pass file paths easily
    parser = argparse.ArgumentParser()
    parser.add_argument('--video', required=True)
    parser.add_argument('--csv', required=True)
    args = parser.parse_args()
    
    print("Step 1: Analyzing video frames smoothly on CPU...")
    video_guesses = process_video(args.video)
    
    print("Step 2: Merging data with Collar IMU to fix errors...")
    merged_timeline = fuse_sensors(args.csv, video_guesses)
    
    # Save the output timeline to a file named timeline.json
    output_file = "timeline.json"
    with open(output_file, 'w') as f:
        json.dump(merged_timeline, f, indent=4)
        
    print(f"Done! Successfully generated the output file: {output_file}")

if __name__ == "__main__":
    main()