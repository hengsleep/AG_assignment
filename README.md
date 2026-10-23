# Agentic Robotics Exercise Repository – Getting Started

## 1. Clone the Official Exercise Repository

> [!CAUTION]
> **Do NOT fork the official exercise repository.** You may not be able to change the visibility of
> a forked repository on GitHub. Instead, follow the instructions below to create your own private
> repository.

> [!TIP]
> **Already using a fork?** Skip this step and proceed to Step 2. Navigate to your existing local
> repository directory instead of cloning the official repository again.

If you are starting fresh, clone the official exercise repository to your local machine:

```bash
git clone https://github.tik.uni-stuttgart.de/ac137293/agentic-robotics
cd agentic-robotics
```

## 2. Set Up Your Private Repository

### If you have already forked the repository

Navigate to your existing local repository's root directory and configure the official exercise
repository as `upstream`:

```bash
git remote add upstream https://github.tik.uni-stuttgart.de/ac137293/agentic-robotics.git
```

If a remote named `upstream` already exists, update its URL instead:

```bash
git remote set-url upstream https://github.tik.uni-stuttgart.de/ac137293/agentic-robotics.git
```

Then proceed to Step 3.

### If you are setting up a private repository from scratch

1. Create an **empty private repository** under your TIK GitHub account. Do **NOT** initialize it
   with a README, license, or `.gitignore`.

   <img src="image.png" alt="Creating a private repository" width="520"/>

2. Open a terminal in the local `agentic-robotics` repository directory and configure the remotes:

    ```bash
    git remote rename origin upstream
    git remote add origin <your-private-repo-link>
    git push -u origin main
    ```

   * Replace `<your-private-repo-link>` with the URL of your newly created private repository.
   * These commands rename the official repository's remote to `upstream`, configure your private
     repository as `origin`, and push the existing commit history to your private repository.

> [!NOTE]
> Append `group-xx` to your private repository's name, replacing `xx` with your assigned group
> number.

## 3. Verify Your Repository Setup

Run the following command to verify that your remotes are configured correctly:

```bash
git remote -v
```

* `origin` must point to **your private repository**.
* `upstream` must point to **the official exercise repository**.

> [!IMPORTANT]
> Complete all exercises in your private repository and push your changes to `origin`. Fetch updates
> and new exercises from `upstream`.

## 3. Workflow: Get New Exercises

Whenever new exercises or updates are published, synchronize your local repository:

``` bash
git status
git add .
git commit -m "Save current work"
git fetch upstream
git switch main
git merge upstream/main
git push origin main
```

Your private repository will now contain the latest exercises alongside your solutions.

> [!TIP]
> If your working tree is clean, skip the `git add` and `git commit` commands. Always save your work
> before merging updates.

> [!WARNING]
> Resolve any merge conflicts before pushing. Avoid `git reset --hard` and `git push --force`, as
> they may cause you to lose work.

## 4. Set Up Your Environment

Follow the setup instructions provided for the exercises. Install the required dependencies and make
sure your environment is working before you start.

## 5. Work on the Exercises

* Read the instructions for each exercise carefully.
* Complete the exercises in the designated files or directories.
* Keep your changes organized and follow the existing project structure.
* Test your solutions before committing your changes.

## 6. Commit and Push Your Changes

Save your work regularly using Git.

``` bash
git add .
git commit -m "Complete exercise 1"
git push origin main
```

## 7. Keep Your Work Up to Date

When new exercises or corrections are added to the official repository, you may need to synchronize
your private repository with the upstream repository.

## 8. Submission

* All required exercise tasks are completed and present in the `main` branch.
* Your latest changes have been pushed to your private repository in GitHub within the
submission deadline.
* Your repository is accessible to the instructor.
* Any additional submission requirements have been fulfilled.

## 9. Would you need any help?

If you encounter problems, first check the exercise instructions. If you still need help,
contact the instructor and include a clear description of the issue and any relevant error
messages.

Good luck, and have fun working through the exercises! :slightly_smiling_face:
