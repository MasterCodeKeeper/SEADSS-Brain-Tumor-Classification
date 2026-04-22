# Contributing Guide — Git Workflow
**Read this before making any changes to the repo.**

If you have never used Git before, read every word. If you're experienced, skip to the Branch Names section.

---

## The Big Picture — Why We Use Branches

Think of the repo like a Google Doc with versions:

- **`main`** — the final, clean version. Only Tyrae merges here. Never work directly on this branch.
- **`develop`** — the shared working version. Everyone merges their finished work here first.
- **Your personal branch** — your own copy where you do all your work. Nobody else touches it.

The flow is always:
```
develop → your-branch (you work here) → develop (when done) → main (final submission)
```

---

## One-Time Setup (do this once, the first day)

### 1. Install Git
Check if Git is installed:
```bash
git --version
```
If you see a version number (e.g. `git version 2.50.1`), you're good. If not, download it from https://git-scm.com/downloads.

### 2. Clone the repo
```bash
git clone https://github.com/MasterCodeKeeper/ml-group3-brain-tumor.git
cd ml-group3-brain-tumor
```
This downloads the entire project to your computer. You only do this once.

### 3. Switch to the develop branch
```bash
git checkout develop
```
You should see: `Switched to branch 'develop'`

### 4. Create your personal branch
Use this exact format: `yourname/your-task`

```bash
git checkout -b yourname/your-task
```

**Each person's branch name:**
| Person | Branch name |
|--------|-------------|
| Milad | `milad/data-pipeline` |
| Julian | `julian/model-training` |
| Kevin | `kevin/evaluation` |
| Hameedreza | `hameedreza/gradcam` |
| Sebastian | `sebastian/uncertainty` |
| Chidera | `chidera/docs` |

Example for Julian:
```bash
git checkout -b julian/model-training
```

You should see: `Switched to a new branch 'julian/model-training'`

---

## Daily Workflow (every time you work on the project)

### Step 1 — Get the latest changes before you start
Every time you sit down to work, pull the latest version of develop first:
```bash
git checkout develop
git pull origin develop
git checkout yourname/your-task
git merge develop
```
This makes sure you have everyone else's latest work before you start. If you skip this, you'll get conflicts later.

### Step 2 — Do your work
Open your notebook in VS Code. Make your changes. Run your cells.

### Step 3 — Save your work to GitHub (commit + push)
After you finish a chunk of work (doesn't have to be everything — even partial progress is fine):

```bash
# See what files you changed
git status

# Stage the files you want to save
git add notebooks/your-notebook.ipynb
# Or to add everything you changed:
git add .

# Save with a message describing what you did
git commit -m "Add Step 4 augmentation logic"

# Push to GitHub
git push origin yourname/your-task
```

After the first push, Git may ask you to set the upstream — if you see that message, run exactly what it suggests (it will look like `git push --set-upstream origin yourname/your-task`).

**How often should you commit?**
Every time you finish a step in your notebook. You can never commit too often. If something breaks, you can always go back to the last commit.

---

## When You're Done — Open a Pull Request

A Pull Request (PR) is how you ask Tyrae to review and merge your work into `develop`.

1. Go to https://github.com/MasterCodeKeeper/ml-group3-brain-tumor
2. You'll see a yellow banner saying **"yourname/your-task had recent pushes"** — click **"Compare & pull request"**
3. Set it up like this:
   - **base:** `develop` ← this is important, don't merge into `main`
   - **compare:** `yourname/your-task`
   - **Title:** something clear like `Milad: data pipeline complete`
   - **Description:** briefly list what you did and what the next person needs to know
4. Click **"Create pull request"**
5. Message Tyrae on Teams so she can review it

---

## If You Get a Merge Conflict

A merge conflict means two people edited the same line of the same file. It looks scary but it's fixable.

VS Code will show the conflict with colored blocks. You'll see options like "Accept Current Change" or "Accept Incoming Change". Pick whichever version is correct, save the file, then:

```bash
git add .
git commit -m "Resolve merge conflict"
git push
```

If you're unsure what to keep, message Tyrae before changing anything.

---

## What NOT to Do

- **Do not work directly on `main` or `develop`** — always work on your personal branch
- **Do not force push** (`git push --force`) — this can delete others' work
- **Do not commit the dataset** — the `data/raw/` folder is gitignored, meaning Git ignores it on purpose. Images are too large for GitHub.
- **Do not commit model checkpoints** — `models/*.pth` files are also gitignored. Share them via Teams or Google Drive if needed.

---

## Quick Reference Card

```bash
# Check which branch you're on
git status

# Get latest from GitHub
git pull

# See what you've changed
git diff

# Stage + commit + push (the save-your-work sequence)
git add .
git commit -m "your message here"
git push

# Switch branches
git checkout branch-name

# Create a new branch
git checkout -b new-branch-name
```

---

## Questions?
Message Tyrae on Teams. Don't guess — ask.
