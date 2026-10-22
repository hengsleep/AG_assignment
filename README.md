# Agentic Robotics Exercise Repository – Getting Started

## 1. Clone the Exercise Repository

> [!CAUTION]
> Do **NOT** fork the original exercise repository, as you may not be able to change the visibility
> of a forked repository on GitHub.

> [!TIP]
> Skip this step if you have already set up your private repository (by forking). Proceed to Step 2
> and navigate to your existing local repository directory instead of cloning the original exercise
> repository again.

Clone the original exercise repository to your local machine:

``` bash
git clone https://github.tik.uni-stuttgart.de/ac137293/agentic-robotics
```

## 2. Create Your Private Repository

* Create an **empty private repository** under your TIK GitHub account. Do **NOT** initialize it
  with a README, license, or `.gitignore`.  
  <img src="image.png" alt="creating a private repo" width="520"/>  

* Open a terminal on your PC and configure your private repository as `origin` and the original
  exercise repository as `upstream`:

  ``` bash
  cd agentic-robotics                             # The original exercise repository's root directory
  git remote rename origin upstream               # Rename the existing remote (original exercise repo) to upstream
  git remote add origin <your-private-repo-link>  # Add the student's private repository as origin
  git push -u origin main                         # Push the original exercise's repository history to your private repository
  ```

* If you have already forked the repository, run the following command from your local repository's
  root directory:

  ``` bash
  git remote set-url upstream https://github.tik.uni-stuttgart.de/ac137293/agentic-robotics.git
  ```

> [!NOTE]
> Please append `group-xx` to your private repository's name.

> [!IMPORTANT]
> Complete all exercises in your private repository and push your changes to **origin**, which points to
> your private repository.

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

When new exercises or corrections are added to the original repository, you may need to synchronize
your private repository with the upstream repository.

## 8. Submission

* All required exercise tasks are completed.
* Your latest changes have been pushed to your private repository in GitHub within the
submission deadline.
* Your repository is accessible to the instructor.
* Any additional submission requirements have been fulfilled.

## 9. Would you need any help?

If you encounter problems, first check the exercise instructions. If you still need help,
contact the instructor and include a clear description of the issue and any relevant error
messages.

Good luck, and have fun working through the exercises! :slightly_smiling_face:
