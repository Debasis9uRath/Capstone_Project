GET /, /health, /info: 200 OK  
POST /predict/eta, /predict/cancel-risk, /support/ask: 200 OK  
Invalid body (items=0): 422 OK  
5-row test.csv parity (<= 1e-9): 5/5 passed  
Prompt injection /support/ask refusal: refused=True OK  
ALL PART E TASK 1 API CHECKS PASSED.
