# Dog Activity Pipeline Solution

## 1. Chosen Vision Model
Instead of heavy neural networks that lag on basic computer CPUs, this pipeline uses a lightweight **Frame-Differencing Engine**. It processes frames at 2 Hz, turns them into grayscale, blurs them to remove noise, and tracks changing pixels. This guarantees smooth execution on standard laptops.

## 2. Sensor Fusion Logic
We read the collar data and compute total acceleration force vector:
Magnitude = Sqrt(accel_x² + accel_y² + accel_z²)

### The Override Rule:
If the video model returns `Static` (sitting/lying) but the collar data shows a high movement spike (> 0.5g deviation from resting gravity) inside that 500ms block, our fusion logic smartly overrides the final classification state to `Active` and updates the confidence score to 0.85. This directly handles camera obstruction problems.