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

## Use of AI assistants

We used Claude to help plan the project and write code. Each team member must be
able to explain the code.
