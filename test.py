import requests

try:
    print("Sending request...")

    res = requests.post(
        "http://127.0.0.1:5000/generate",
        json={"prompt": "futuristic sports car"},
        timeout=300
    )

    print("Response received!")
    print(res.status_code)
    print(res.text)

except Exception as e:
    print("ERROR:", e)