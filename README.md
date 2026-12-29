# MotionAi

Finds the joints of a body, names the movement and guesses the next one.

<img src=".github/assets/poster.svg" width="100%" alt="MotionAi. Finds the joints of a body, names the movement and guesses the next one. A pose model places 17 points on the body. A second model names the movement: walking, running, sitting… A third model predicts where the points go next.">

## How it works

1. A pose model places 17 points on the body.
2. A second model names the movement: walking, running, sitting…
3. A third model predicts where the points go next.

## What is inside

- The three models, with their training code and weights
- API, video processing and export
- Dashboard for a video or a demo movement

## Good to know

The demo mode uses simulated movements, so it works without a camera.

## Run it

```bash
pip install -r motion_ai/requirements.txt
python motion_ai/inference.py --webcam

# dashboard
npm install
npm run dev        # http://localhost:3003
```

These commands come from the project files. They have not been tested again for this page.

## Built with

Python, NumPy, FastAPI, Next.js.

## Licence

See [LICENSE](LICENSE).

---

Made by [Selma Haci](https://github.com/selmahacii).
