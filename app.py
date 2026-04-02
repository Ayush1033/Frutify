from flask import Flask, request, jsonify, render_template
from PIL import Image
from model import analyze_image
from flask import send_from_directory
import os

app = Flask(__name__, static_folder='static', template_folder='templates')

MODEL_PATH = r"C:\Users\Asus\Documents\BasicJavaFiles\Fruitify\fruit_model.pth"

@app.route('/')
def index():
    return render_template('index.html')

# Serve gradcam_results as static files
@app.route('/gradcam_results/<filename>')
def gradcam_file(filename):
    return send_from_directory('gradcam_results', filename)

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'no image provided'}), 400
    
    file = request.files['image']
    img = Image.open(file.stream).convert('RGB')  # img is now a PIL image

    # ✅ Pass the model path here
    result = analyze_image(img, model_path=MODEL_PATH)
    gradcam_rel_path = os.path.relpath(result['gradcam_path'], start='.')  # relative to project root

    return jsonify({
        'predicted_class': result['class'],
        'confidence': result['confidence'],
        'gradcam_path': gradcam_rel_path.replace('\\', '/')  # fix backslashes on Windows)
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
