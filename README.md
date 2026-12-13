# PDC Assignment 2 – Food-101 classifier (FA23-BCS-062)

ResNet-50 fine-tuned on Food-101 with 2× T4 GPUs on Kaggle. It's served by FastAPI in Docker on AWS EC2, and Jenkins retrains and redeploys it when a new data batch is pushed.

```
config/fa23-bcs-062.json   my split config (seed 798704340)
split.py                   instructor's split script (unchanged)
data/                      data batches (batch_XX.csv: image_id,label)
kaggle/train.py            training script that runs on Kaggle (first run + retrain)
kaggle/kernel-metadata.json
app/main.py                FastAPI app: GET /accuracy, POST /predict
Dockerfile
jenkins/build.sh           Jenkins "Execute shell" step
scripts/                   one-time setup helpers
```

## How the pipeline works

1. The grader pushes `data/batch_01.csv` to GitHub, and the webhook starts the Jenkins build.
2. Jenkins uploads the batch as a new version of the private Kaggle dataset `fa23-bcs-062-batches`.
3. Jenkins pushes `kaggle/` with `kaggle kernels push --accelerator NvidiaTeslaT4`. The Kaggle run loads the last `model.pt` from `fa23-bcs-062-checkpoint` and trains 5 epochs on the batch plus 30,000 random `train.txt` images. Then it evaluates on `test.txt` and writes `model.pt` and `metrics.json`.
4. Jenkins polls `kaggle kernels status` with a 40-minute limit, then downloads the output.
5. **Gate.** If the new accuracy is higher than what the app's `/accuracy` reports, Jenkins:
   - uploads the new checkpoint
   - builds the image and pushes `:latest` and `:build-N`
   - replaces the container
   - prints **model deployed**

   Otherwise it prints **model rejected**.

---

## Setup, step by step

### 0. Accounts
- Kaggle: phone-verify your account, which you need for GPUs and internet. Go to **Settings → API → Generate New Token** and copy the token.
- Docker Hub: go to **Account settings → Personal access tokens** and create a Read & Write token.
- GitHub: create the repo **pdc-a2-fa23-bcs-062** and add `qasimalik@gmail.com` as a collaborator.

### 1. EC2 machine
The VM needs **at least 4 GB RAM** (for example t3.medium) and about 30 GB of disk, because Jenkins and the app both run on it.
In the Security Group, open inbound ports **22, 8080 (Jenkins) and 8000 (app)**.

```bash
ssh -i key.pem ubuntu@16.176.151.170
git clone https://github.com/<your-github>/pdc-a2-fa23-bcs-062.git && cd pdc-a2-fa23-bcs-062
bash scripts/ec2_setup.sh          # Docker, Jenkins, Kaggle CLI; prints Jenkins password
exit                               # log in again so docker works without sudo
```

### 2. Put your Kaggle username in the files (once), then commit
```bash
bash scripts/set_usernames.sh <kaggle-username>
git add -A && git commit -m "set kaggle username" && git push
```

### 3. First training run (Part-I, about 1 hour on Kaggle)
```bash
export KAGGLE_API_TOKEN=<your token>
bash scripts/kaggle_setup.sh <kaggle-username>     # creates 2 private datasets + starts training
kaggle kernels status <kaggle-username>/pdc-a2-fa23-bcs-062-train   # wait for COMPLETE
```
The log should show `GPU count: 2`, and the final `TEST ACCURACY` should be about 0.80 or higher.

### 4. Deploy the first model
```bash
docker login -u <dockerhub-username>               # paste the access token
bash scripts/deploy_first_model.sh <kaggle-username> <dockerhub-username>
curl http://16.176.151.170:8000/accuracy
curl -F image=@some_food.jpg http://16.176.151.170:8000/predict
```
On Docker Hub, make sure the repo **fa23-bcs-062-food101** is **Public**.

### 5. Speedup numbers (for the report)
1. Open a new Kaggle notebook. Set **Accelerator: GPU T4 x2** and **Internet: On**, and add the dataset `dansbecker/food-101`.
2. Cell 1: `%%writefile train.py`, then paste `kaggle/train.py`.
3. Cell 2: `!BENCH_GPUS=1 python train.py`
4. Cell 3: `!BENCH_GPUS=2 python train.py`

Each cell prints `BENCHMARK: one epoch ... = X min`. Speedup = 1-GPU time ÷ 2-GPU time.

### 6. Jenkins
Open `http://16.176.151.170:8080`, use the password from step 1, and install the suggested plugins.

1. **Manage Jenkins → Credentials → (global) → Add**:
   - *Secret text*, ID `kaggle-token`: your Kaggle token
   - *Username with password*, ID `dockerhub`: your Docker Hub username + access token
2. **New Item → Freestyle project** `pdc-a2`:
   - *Source Code Management → Git*: your repo URL, branch `*/main` (add GitHub credentials if the repo is private)
   - *Build Triggers*: tick **GitHub hook trigger for GITScm polling**
   - *Build Environment*: tick **Use secret text(s) or file(s)**:
     - Secret text: variable `KAGGLE_API_TOKEN`, credential `kaggle-token`
     - Username and password (separated): `DOCKER_USER` / `DOCKER_TOKEN`, credential `dockerhub`
   - *Build Steps → Execute shell*: `bash jenkins/build.sh`
3. **Manage Jenkins → Security → Authorization**: choose **Logged-in users can do anything** and tick **Allow anonymous read access**.
4. **GitHub repo → Settings → Webhooks → Add**:
   - URL: `http://16.176.151.170:8080/github-webhook/`
   - Content type: `application/json`
   - Event: just the push event

### 7. Test the whole loop yourself
You need your own `train.txt`, and the images stay on Kaggle. So make it in the same Kaggle notebook from step 5:
```
!python -c "from train import find_food_root; print(find_food_root())"   # prints the Food-101 folder
%%writefile split.py      <- paste split.py
!echo '{"seed": 798704340, "train_frac": 0.7, "test_frac": 0.2}' > cfg.json
!python split.py cfg.json <folder printed above> /kaggle/working
```
Download `train.txt` from the notebook's output panel and copy it into the repo on the EC2 machine. Then:
```bash
python scripts/make_test_batch.py train.txt data/batch_test01.csv 1000
git add data/batch_test01.csv && git commit -m "test batch" && git push
```
The Jenkins build should start by itself, take about 15–25 minutes, and end with `model deployed` or `model rejected`.
