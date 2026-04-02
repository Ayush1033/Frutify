import requests

URL = 'http://127.0.0.1:5000/predict'

def run(path):
    with open(path, 'rb') as f:
        files = {'image': f}
        r = requests.post(URL, files=files)
        print(r.status_code, r.text)


if __name__ == '__main__':
    import sys
    if len(sys.argv) < 2:
        print('Usage: python run_predict.py <image-file>')
    else:
        run(sys.argv[1])
