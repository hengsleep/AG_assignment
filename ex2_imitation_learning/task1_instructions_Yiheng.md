
# Ex2 – Demonstration Recording and Dataset Collection Instructions

## 1. Data Collection Requirements

The objective is to collect at least **200 successful human demonstrations** for training the Magni mobile robot using imitation learning.

There are two required scenario splits:

| Scenario        | Description                                                                                                                      | Minimum Successful Episodes | Minimum Distinct Layouts |
| --------------- | -------------------------------------------------------------------------------------------------------------------------------- | --------------------------: | -----------------------: |
| `train`       | Single-target scenario: navigate to the only flag while avoiding obstacles.                                                      |                         120 |                       60 |
| `train_multi` | Multi-target scenario: navigate to the specified flag among 2–3 flags of different colours, following the language instruction. |                          80 |                       40 |
| **Total** |                                                                                                                                  |               **200** |            **100** |

### Recommended Collection Strategy

The simplest strategy is to collect **two successful episodes from each layout**, using two different starting configurations.

- `train`: 60 layouts × 2 successful episodes = 120 episodes.
- `train_multi`: 40 layouts × 2 successful episodes = 80 episodes.

This is one recommended strategy, not a strict requirement. The number of successful episodes per layout can vary, provided that both the episode and distinct-layout quotas are satisfied.

**Important terminology:**

- **Layout:** A specific environment configuration, including the arrangement of walls, obstacles and flags.
- **Variant:** A different initial configuration within the same layout, such as a different robot starting position or orientation. In multi-target scenarios, the selected target may also change.

Changing the starting position using a different variant does not count as a new layout.

The demonstrations should also include some recovery behaviours from difficult initial configurations. For example, if the robot initially faces a wall, the operator should demonstrate how to turn away from it, recover and continue navigating towards the target. These recovery demonstrations must be recorded within the `train` or `train_multi` splits.

---

## 2. Starting the Recording Software

Run the following commands from the `ex2_imitation_learning/` directory after installing all required dependencies.

**Single-target scenarios:**

```bash
python scripts/record_demos.py --operator your_name --split train
```

**Multi-target scenarios:**

```bash
python scripts/record_demos.py --operator your_name --split train_multi
```

Replace `your_name` with the actual operator's name.

Both commands write to the same default dataset:

```text
data/magni_demos/
```

**Important:** All group members must use consistent sensor configurations throughout data collection. Agree on the sensor settings before starting the official recording process.

---

## 3. How to Record a Successful Demonstration

Follow these steps for each layout.

### Step 1 – Start Recording

1. Check the language instruction displayed in the simulation window.
2. Press **6** to start recording.
3. Use the arrow keys to control the robot.
4. Press **Space** to reset the linear and angular velocity setpoints to zero.

### Step 2 – Navigate to the Target

Drive the robot using the front-facing camera and LiDAR information.

- Search for the target flag.
- Avoid walls, boxes and cylinders.
- Follow the displayed language instruction.
- Navigate towards the correct flag.

The robot is automatically considered successful when its axle centre enters a radius of **0.30 m** around the specified target.

Once the success condition is reached, the system automatically handles the recording and saving process.

**Important:** Do not press **7** before reaching the target if you intend to record a successful demonstration. Pressing 7 manually ends and saves the episode as `stopped`, which does not count towards the successful episode quota.

### Step 3 – Record Another Variant of the Same Layout

After completing the first successful episode:

1. Press **9** to switch to another variant within the same layout.
2. Press **6** to start the next recording.
3. Successfully navigate to the target again.

This gives you a second successful episode from the same layout, but with a different initial configuration.

For multi-target scenarios, always check the displayed instruction again because the selected target may change between variants.

### Step 4 – Move to the Next Layout

After collecting the required demonstrations for the current layout:

- Press **Enter** to switch to the next layout.
- Repeat the recording procedure.

To resume collection from a specific layout index, use:

```bash
python scripts/record_demos.py --operator your_name --split train --start-index 20
```

For multi-target collection:

```bash
python scripts/record_demos.py --operator your_name --split train_multi --start-index 20
```

Resuming an existing dataset and selecting a starting layout index are two separate operations. The existing dataset can be continued, while `--start-index` explicitly determines which layout index to begin with.

This is useful when dividing data collection responsibilities among group members.

---

## 4. Keyboard Controls Reference

| Key                 | Function                                     |
| ------------------- | -------------------------------------------- |
| Arrow Up            | Increase forward velocity                    |
| Arrow Down          | Increase backward velocity                   |
| Arrow Left          | Turn left                                    |
| Arrow Right         | Turn right                                   |
| Space               | Set linear and angular velocity to zero      |
| **6**         | Start recording                              |
| **7**         | Manually end and save as `stopped`         |
| **8**         | Discard the current recording                |
| **9**         | Switch to another variant of the same layout |
| **Enter**     | Switch to the next layout                    |
| **Backspace** | Restart the current scenario                 |

Only episodes with the outcome `success` count towards the required 200 successful demonstrations.

Episodes marked as `stopped`, `collision` or `timeout` do not count towards the successful episode quota.

---

## 5. What Happens to the 200 Demonstrations Afterwards?

The collected demonstrations will be used for imitation learning.

During recording, the system captures the robot's observations and the human operator's control actions every **0.05 seconds (20 Hz)**.

For example, a 10-second successful trajectory contains approximately 200 frames.

Each frame contains:

- RGB image from the front-facing camera.
- LiDAR measurements.
- Current measured robot velocity `[v, w]`.
- Language instruction.
- Human control action `[v, w]`.

The observations and language instruction form the model input, while the human control action provides the supervision signal.

Single-target demonstrations teach the robot general target-searching and obstacle-avoidance behaviours.

Multi-target demonstrations teach the robot to use language instructions to distinguish between different target colours.

### Task 2 – Dataset Processing

After collection, Task 2 processes the demonstrations:

1. Organises episode metadata and associates each episode with its layout and variant.
2. Validates the dataset to detect missing, invalid or inconsistent data.
3. Splits the dataset into training and validation sets.
4. Applies image, LiDAR and velocity/action preprocessing.
5. Applies data augmentation to training samples where appropriate.
6. Provides batches in the formats required by ACT and SmolVLA.

**Important:** The dataset must be split by layout, not randomly by individual episodes. All variants belonging to the same layout must remain in either the training set or the validation set.

By default, approximately 15% of the layouts are reserved for validation. Therefore, not all 200 demonstrations will be used for model training.

### Task 3 – ACT

ACT (Action Chunking with Transformers) learns to predict a sequence of future robot actions.

By default, the model receives an observation and predicts the next 20 control actions:

```text
[20, 2]
```

Each action contains:

```text
[v, w]
```

At 20 Hz, 20 actions correspond to approximately one second of robot movement.

The predicted actions are compared against the human demonstrations during training. Padding masks are used to ignore artificial padding at the ends of trajectories.

### Task 4 – SmolVLA

SmolVLA will be fine-tuned using the same demonstration dataset.

The VLA data loader preserves language instructions, LeRobot-compatible feature names and physical units for velocity and actions.

Multi-target demonstrations are particularly important here. For example, when both a red flag and a blue flag are visible, the instruction `Go to the blue flag` helps the model learn which target the human operator intended to approach.

The ACT and SmolVLA training implementations will be provided in subsequent assignment releases.

---

## 6. Final Collection Checklist

Before considering data collection complete, verify the following:

- [ ] At least 120 successful `train` episodes.
- [ ] At least 60 distinct `train` layouts.
- [ ] At least 80 successful `train_multi` episodes.
- [ ] At least 40 distinct `train_multi` layouts.
- [ ] At least 200 successful episodes in total.
- [ ] At least 100 distinct layouts in total.
- [ ] Multiple starting configurations (variants) are represented.
- [ ] Some successful recovery demonstrations from difficult starting configurations are included.
- [ ] All group members use consistent sensor configurations.
- [ ] The dataset passes the required validation checks.

**Main objective:** Collect diverse, successful, human-operated navigation demonstrations that teach Magni how to search for targets, understand language instructions and avoid obstacles.
