# Project 3: Specialised Models vs. LLM

We run two approaches on the same Arabic YouTube data and measure which one does
better on text, images and speech, and at what cost.

**Team:** Rida Shaddad (comparison), Batoul Sayyed (text), Lynn Atwi (images and speech)

## Set up (once)

You need Python 3.11 or newer. Open a terminal in this folder and run:

**Windows**

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

**Mac or Linux**

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Then open `.env` in a text editor, paste your Apify key after `APIFY_TOKEN=` and save.
Never upload `.env` to GitHub.

## Step 1: collect the data

Run every command from the project folder, with `.venv` activated.

**1a. Find videos.** Change the searches in `data/searches.txt` if you like, then run:

```
python src/scraping/find_videos.py
```

This saves a list in `data/videos_found.csv` (most commented first) and the videos'
pictures in `data/image_candidates/`. Copy the best 10 pictures into `data/images/`.
Each must clearly show at least three different objects that YOLO knows.

**1b. Collect the comments.** Paste about 10 video links into `data/videos.txt`, one per
line. Test with 5 comments per video first:

```
python src/scraping/collect_comments.py --per-video 5
```

If `data/comments_raw.csv` looks right, collect everything:

```
python src/scraping/collect_comments.py --overwrite
```

**1c. Clean the comments.** This part is free:

```
python src/scraping/clean_comments.py
```

**1d. Save the audio.** Write 5 clips in `data/audio_clips.txt`, then run:

```
python src/scraping/collect_audio.py
```

Steps 1a and 1b use Apify credit and stop at 1 USD per run. Change this with `--max-cost`.

### What is in `data/comments.csv`

| Column | Meaning |
| --- | --- |
| comment_id | YouTube's ID for the comment |
| post_id | The ID of the video |
| user | An anonymous name, such as user_001 |
| date | Approximate date of the comment |
| likes | Number of likes |
| text | The comment without links. We label this one, and both pipelines read it. |
| text_normalised | The same comment with standard Arabic spelling. Used to find duplicates and to match names when scoring. |

## Step 2: label the data by hand

**2a. Make the labelling sheets.** This chooses 150 comments at random and makes one sheet
for Rida, one for Lynn, and one for the objects in the 10 images:

```
python src/evaluation/make_sheets.py
```

**2b. Fill in the sheets** in `data/gold/`, following the Labelling Rules in Notion. Both
labellers work alone. The 5 audio transcripts are typed by hand in `data/gold/transcripts/`.

**2c. Compare the two comment sheets.** This prints Cohen's kappa and makes two short sheets
with only the differences, `settle_sentiment.xlsx` and `settle_names.xlsx`:

```
python src/evaluation/settle_labels.py
```

**2d. Make the final answer key.** When the `final` column of both sheets is filled in, run
the same command again. It checks every label and saves `data/gold/comments_final.csv`.

Nobody looks at model results on this data before the answer key is final.

## Step 3: run Pipeline A, the specialised models

These run on your own computer and are free. The models are downloaded the first time:

```
python src/text/pipeline_a.py
python src/vision/detect_objects.py
python src/speech/transcribe_audio.py
```

## Step 4: run Pipeline B, the LLM

Add the line `GEMINI_API_KEY=` to `.env` and paste your Gemini key after it. Then run:

```
python src/llm/run_text.py
python src/llm/run_images.py
python src/llm/run_audio.py
```

## Step 5: score both pipelines

First test the scoring code on small examples, then score the real results:

```
python src/evaluation/test_score.py
python src/evaluation/score.py
```

This saves the comparison table in `outputs/tables/` and two charts in `outputs/figures/`.

## Use of AI assistants

We used Claude to help plan the project, write code, choose the 10 images, draft parts of the
report and organise our workspace. The labels were made by hand. Each team member must be able
We used Claude to help plan the project and organize our workspace. The labels were made by hand. Each team member must be able
to explain the code.
