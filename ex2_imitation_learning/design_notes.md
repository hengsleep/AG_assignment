# Data preparation choices

The current local experiment uses a mixed dataset. At verification it contained 59 human episodes and 210 synthetic episodes. Synthetic episodes retain their provenance metadata. The keyboard recording requirement for the course must be assessed using human episodes.

The recorded camera is 128 by 96 pixels. Preprocessing preserves that resolution and uses ImageNet channel normalization for ACT. The 27 LiDAR beams are retained and scaled by the recorded maximum range of 4 metres. Keeping all beams avoids discarding obstacle measurements from this already sparse scan.

Measured velocity and commanded actions use hardware-bound normalization. The inverse action transform recovers physical control units. Mean/std normalization is also supported and is fitted using only the selected training episodes.

Layouts are assigned as whole groups, stratified by the original single-goal and multi-goal split. The validation fraction is 0.15 and the split seed is 0. The current mixed dataset yields 227 training episodes on 115 layouts and 42 validation episodes on 21 layouts. No layout occurs in both sets.

Each sample includes the current observation and 20 actions starting at that observation, covering one second at 20 Hz. Episode-tail padding repeats the final action and is marked by action_is_pad. Training losses must ignore those padded positions.

Training augmentation uses the existing configured small image shifts, brightness, contrast and saturation perturbations, plus LiDAR noise and dropout. Validation has no augmentation and no shuffling. Batch size is 32 and worker count is zero.

The VLA format returns resized images in [0, 1], all LiDAR beams in metres, physical state and action values, and instruction strings. The ACT format applies the saved preprocessor. Sensor configuration is recovered from recorded metadata.

Validation on the current mixed dataset checked 269 episodes and 44,951 frames, including first and last images, with zero errors or warnings. Both ACT and VLA batch previews were generated successfully.
