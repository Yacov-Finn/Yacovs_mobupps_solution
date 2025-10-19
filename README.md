# MobUpps — ML Engineer Home Assignment

## 🧠 Overview  
This project implements a **production-ready similarity service** for app embeddings, with built-in **A/B testing** and **REST API** endpoints.  
It demonstrates model version management, Dockerization, and AWS deployment (ECR → ECS Fargate).

---

---

## 📥 Data Setup

Download the provided data files and place them in a folder named `data/` at the project root:

Required files:
- `mock_embeddings_v1.pkl`
- `mock_embeddings_v2.pkl`
- `sample_apps.csv`
- `historical_performance.csv`
- `README.md` (optional, data format documentation)


---

##  Local Setup

### 1. Clone repo and install dependencies
```bash
git clone git@github.com:Yacov-Finn/Yacovs_mobupps_solution.git
cd Yacovs_mobupps_solution
python -m venv .venv
source .venv/bin/activate   # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
```

### 2. Run locally with Docker

docker build -t mobupps-similarity .
docker run --rm -p 8000:8000 \
  -e AB_SPLIT=0.7 \
  -e MODEL_VERSION=v1 \
  mobupps-similarity

### 3. Test API endpoints

Go to 👉 http://localhost:8000/docs

Available routes:
GET /health – Health check
POST /find-similar – Find top-K similar apps
GET /metrics – Service metrics

### 4. AWS Deployment (As Implemented)

Deployed on Amazon ECS Fargate with:

Container image stored in Amazon ECR
Public subnet & security group (port 8000)
IAM roles: AWSServiceRoleForECS, ecsTaskExecutionRole
Temporary demo endpoint:
http://34.243.196.0:8000/docs
(public test endpoint — no authentication, for review only)