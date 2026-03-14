# Lab 4: Automated Model Deployment using GitHub Actions (CI/CD)

This is the completed assignment for **Lab 4**. The objective of this repository is to build a CI/CD pipeline that automatically trains a machine learning model, evaluates its metrics, and conditionally deploys it as a FastAPI Docker container if the model improves.

## Student Details
- **Name:** Mode Ruthwik
- **Roll Number:** 2022BCS0135

## CI/CD Pipeline Overview
The pipeline consists of two primary jobs, triggered on pushing to the `main` branch:

1. **Train (Continuous Integration):**
   - Sets up Python 3.11.
   - Installs dependencies.
   - Runs `scripts/train.py` using the dataset at `dataset/winequality-red.csv`.
   - Computes evaluation metrics (`MSE`, `R2 Score`).
   - Uploads the trained `model.pkl` and `metrics.json` as GitHub Artifacts.

2. **Deploy (Continuous Deployment):**
   - Depends on the success of the `train` job.
   - Downloads the model and metrics artifacts.
   - Extracts the new `R2` score and compares it against the `BEST_R2` repository variable.
   - If the new metric is less than or equal to `BEST_R2`, deployment is skipped, and `"2022BCS0135 ---- Metric did not improve"` is printed.
   - If the new metric is better, the deployment proceeds:
     - The Docker image is built using the new `model.pkl`.
     - The image is pushed to Docker Hub as `<docker_username>/wine_predict_2022bcs0135:latest`.
     - Uses GitHub API to update `BEST_R2` dynamically for future comparison.

## Running Locally

To manually train and test the model:
```bash
# Install dependencies
pip install -r requirements.txt

# Run the training script
python scripts/train.py

# Move the output model to the app folder
cp outputs/model.pkl app/model.pkl

# Run the FastAPI app locally
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## Running Using Docker

Once deployed, you can pull and run the application using:
```bash
docker pull <your_docker_username>/wine_predict_2022bcs0135:latest
docker run -p 8000:8000 <your_docker_username>/wine_predict_2022bcs0135:latest
```

You can test the endpoint using `curl` or Postman:
```bash
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{"alcohol": 9.4, "sulphates": 0.56, "citric_acid": 0.0, "volatile_acidity": 0.7, "density": 0.9978}'
```

**Expected Response format:**
```json
{
  "name": "Mode Ruthwik",
  "roll_no": "2022BCS0135",
  "wine_quality": 5.0
}
```

## Setup Instructions
To duplicate and run this properly in your GitHub environment:
1. Initialize a GitHub Actions Workflow.
2. Set up these Secrets in your repository settings:
   - `DOCKER_USERNAME`
   - `DOCKER_TOKEN`
   - `GH_PAT` (A Personal Access Token)
3. Set up these Variables in your repository settings:
   - `BEST_R2` = `0.48342100093559204`
   - `BEST_MSE` = `0.3375874027186633`
