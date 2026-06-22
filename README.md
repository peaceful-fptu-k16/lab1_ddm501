# Lab 01 - First ML Product

This project turns a trained Iris classifier into a small ML product:

- trains and saves a scikit-learn model as `model.joblib`
- serves predictions with a FastAPI REST API
- validates request data with Pydantic
- runs automated API tests with pytest
- packages the service with Docker and Docker Compose

## Project Structure

```text
first-ml-product/
|-- app/
|   |-- __init__.py
|   |-- main.py
|-- tests/
|   |-- test_api.py
|-- train.py
|-- model.joblib
|-- requirements.txt
|-- Dockerfile
|-- docker-compose.yml
|-- .dockerignore
|-- README.md
```

## Setup

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Check installed versions:

```powershell
python -c "import sklearn, fastapi; print('sklearn', sklearn.__version__); print('fastapi', fastapi.__version__)"
```

## Train The Model

```powershell
python train.py
```

Expected output:

```text
Test accuracy: 1.000
Saved model to model.joblib
```

## Run The API Locally

```powershell
uvicorn app.main:app --reload --port 8000
```

Open:

- `http://localhost:8000/`
- `http://localhost:8000/health`
- `http://localhost:8000/docs`

## API Endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/` | Service status |
| GET | `/health` | Health check |
| POST | `/predict` | Predict Iris species |

Example request:

```powershell
curl.exe -X POST http://localhost:8000/predict `
  -H "Content-Type: application/json" `
  -d "{\"sepal_length\":5.1,\"sepal_width\":3.5,\"petal_length\":1.4,\"petal_width\":0.2}"
```

Expected response:

```json
{"prediction":"setosa","confidence":1.0}
```

## Required Manual Test Cases

| Case | Input | Expected result |
| --- | --- | --- |
| 1 | `5.1, 3.5, 1.4, 0.2` | `200 OK`, prediction `setosa`, confidence returned |
| 2 | `6.7, 3.0, 5.2, 2.3` | `200 OK`, prediction `virginica`, confidence returned |
| 3 | `sepal_length: "abc"` | `422 Unprocessable Entity` |
| 4 | missing `petal_width` | `422 Unprocessable Entity` |

Verified manual results on this machine:

```text
Case 1: {"prediction":"setosa","confidence":1.0}
Case 2: {"prediction":"virginica","confidence":0.96}
Case 3: 422
Case 4: 422
```

Evidence file: `evidence/manual_api_results.txt`

## Run Automated Tests

```powershell
pytest -v
```

Expected result:

```text
6 passed
```

Verified result on this machine:

```text
6 passed, 1 warning
```

Evidence file: `evidence/pytest_output.txt`

## Docker

Build the image:

```powershell
docker build -t iris-api .
```

Run the container:

```powershell
docker run -p 8000:8000 iris-api
```

Or use Docker Compose:

```powershell
docker compose up --build -d
docker compose ps
docker compose logs -f
docker compose down
```

Verified Docker status on this machine:

```text
iris-api   Up (healthy)   0.0.0.0:8000->8000/tcp
```

Swagger UI screenshot: `evidence/swagger_docs.png`
