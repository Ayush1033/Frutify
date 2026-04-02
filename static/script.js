const form = document.getElementById('upload-form');
const status = document.getElementById('status');
const result = document.getElementById('result');

form.addEventListener('submit', async (e) => {
  e.preventDefault();
  status.textContent = 'Uploading...';
  result.textContent = '';
  const input = document.getElementById('image');
  if (!input.files || !input.files[0]) {
    status.textContent = 'No file selected';
    return;
  }
  const fd = new FormData();
  fd.append('image', input.files[0]);

  try {
    const res = await fetch('/predict', { method: 'POST', body: fd });
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();
    status.textContent = 'Done';
    result.textContent = JSON.stringify(data, null, 2);
  } catch (err) {
    status.textContent = 'Error';
    result.textContent = String(err);
  }
});
