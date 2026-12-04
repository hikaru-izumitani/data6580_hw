curl -X POST http://127.0.0.1:5000/v1/california-housing/version/1/predict \
  -H 'Content-Type: application/json' \
  -d '{"features": [8.3252, 41.0, 6.984127, 1.02381, 322.0, 2.555556, 37.88, -122.23]}'