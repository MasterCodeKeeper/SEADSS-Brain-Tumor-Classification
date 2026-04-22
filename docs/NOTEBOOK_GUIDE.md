# Notebook Guide — What They Are and How to Use Them
**Read this if you've never used a Jupyter notebook before.**

---

## What is a notebook?

A Jupyter notebook (`.ipynb` file) is a document that mixes:
- **Text cells** (called Markdown cells) — explanations, instructions, headings
- **Code cells** — Python code that you can run

Think of it like a Word document where some sections are live, runnable code. You run each code cell one at a time, see the output immediately below it, then move to the next one.

**You do NOT copy-paste the code anywhere.** You open the notebook file directly in VS Code, and run the cells inside it.

---

## How to open a notebook in VS Code

1. Open VS Code
2. Click **File → Open Folder** and open the `ml-group3-brain-tumor` folder
3. In the left sidebar (Explorer), open the `notebooks/` folder
4. Click your notebook file (e.g. `02_training_julian.ipynb`)

VS Code will open it. It looks like a document with blocks — those blocks are cells.

**If VS Code asks you to install the Jupyter extension:** click Install and wait. You only do this once.

**If VS Code asks you to select a kernel:** click "Select Kernel" → "Python Environments" → choose Python 3.9 or whichever version you have installed.

---

## How to run a cell

There are two ways:

**Option 1 (keyboard shortcut — fastest):**
Click anywhere inside a cell, then press `Shift + Enter`.
This runs the cell and moves to the next one.

**Option 2 (button):**
Hover over a cell. A play button (▶) appears on the left side. Click it.

**Run cells in order from top to bottom.** Cells can depend on each other — if you skip one, later cells may fail.

---

## What the cell types look like

**Text/Markdown cell** — gray background, formatted text:
> ## Step 1: Set Up the Dataset
> Place `BrainTumor.zip` in the `data/` folder (downloaded from Teams), then run this cell.

You don't run these — they're just instructions. Read them before running the code cell below.

**Code cell** — has a play button on the left, shows `[ ]` or `[1]` beside it:
```python
ZIP_PATH = '../data/BrainTumor.zip'
RAW_DIR  = Path('../data/raw')
```
You run these. The number in `[1]` tells you the order cells were run.

**Output** — appears directly below a code cell after you run it. Could be text, a chart, or an error.

---

## What to edit vs what to just run

Each notebook's first cell tells you exactly what to edit. The general rule:

| What you see | What to do |
|---|---|
| `# TODO: adjust this` | Change the value on that line |
| `# EDIT: ...` | Read the comment and decide if you need to change it |
| Everything else | Just run it without changing anything |

**If a cell has no TODO or EDIT comment, run it as-is.** The code is already written for you.

---

## How to edit a cell

1. Click inside the cell
2. Change the value (e.g. change `MIN_TARGET = 200` to `MIN_TARGET = 300`)
3. Press `Shift + Enter` to save and run

---

## What a successful run looks like

After running a cell, you'll see output below it. Successful output usually looks like:
```
All imports successful
```
or
```
Train: 3150 | Val: 675 | Test: 675
```

**If you see red text, that is an error.** Read the last line of the red text first — it usually tells you exactly what went wrong. Common errors:

| Error message | What it means | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'timm'` | A package isn't installed | Run `pip install timm` in terminal |
| `FileNotFoundError: ../data/BrainTumor.zip` | The zip file isn't in the right place | Move the zip to the `data/` folder |
| `AssertionError: Checkpoint not found` | The previous person's model isn't saved yet | Wait for them to finish and share the file |

---

## How to get the dataset

The dataset is shared via Microsoft Teams: `ml-group3 > Files > shared-assets/BrainTumor.zip`

Download the ZIP and extract it so the files land at `data/raw/{class_name}/image.jpg`.

**Mac/Linux shortcut** — if you extracted to your Downloads folder:
```bash
cp -r ~/Downloads/BrainTumor/* ~/Desktop/ml-group3-brain-tumor/data/raw/
```

After copying, run `ls data/raw/` — you should see 15 folders (one per tumor class).

---

## How to run the full notebook from scratch

If you want to re-run everything from the beginning (e.g. after changing a config value):

1. Click **Run → Restart Kernel and Run All Cells** in VS Code
   (or the double-play button ▶▶ at the top of the notebook)
2. Confirm the restart

This clears all output and re-runs every cell in order.

---

## Saving your work

VS Code auto-saves notebooks. But to make sure your changes go to GitHub, you still need to commit and push — see [CONTRIBUTING.md](../CONTRIBUTING.md).

---

## Questions?

Message Tyrae on Teams. Don't guess — ask.
