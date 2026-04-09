// UI Elements
const fileInput = document.getElementById('audio-upload');
const fileName = document.getElementById('file-name');
const form = document.getElementById('upload-form');
const submitBtn = document.getElementById('submit-btn');
const btnText = submitBtn.querySelector('span');
const loader = document.getElementById('loader');

const resultContainer = document.getElementById('result-container');
const resultLabel = document.getElementById('result-label');
const confBarBg = document.getElementById('confidence-bar-bg');
const confBarFill = document.getElementById('confidence-bar-fill');
const resultMessage = document.getElementById('result-message');

const recordBtn = document.getElementById('record-btn');
const recordText = document.getElementById('record-text');
const recordingIndicator = document.getElementById('recording-indicator');
const timerText = document.getElementById('timer');

// Audio Context Vars
let audioContext;
let mediaStreamSource;
let processor;
let recordingChunks = [];
let sampleRate;
let isRecording = false;
let startTime;
let timerInterval;

// 1. WAV Encoding Tools
function floatTo16BitPCM(output, offset, input) {
    for (let i = 0; i < input.length; i++, offset += 2) {
        let s = Math.max(-1, Math.min(1, input[i]));
        output.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
    }
}
function writeString(view, offset, string) {
    for (let i = 0; i < string.length; i++) {
        view.setUint8(offset + i, string.charCodeAt(i));
    }
}
function encodeWAV(samples, sRate) {
    let buffer = new ArrayBuffer(44 + samples.length * 2);
    let view = new DataView(buffer);
    writeString(view, 0, 'RIFF');
    view.setUint32(4, 36 + samples.length * 2, true);
    writeString(view, 8, 'WAVE');
    writeString(view, 12, 'fmt ');
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, sRate, true);
    view.setUint32(28, sRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeString(view, 36, 'data');
    view.setUint32(40, samples.length * 2, true);
    floatTo16BitPCM(view, 44, samples);
    return new Blob([view], { type: 'audio/wav' });
}

// 2. Microphone Logic
async function toggleRecording() {
    if (!isRecording) {
        try {
            const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
            audioContext = new (window.AudioContext || window.webkitAudioContext)();
            sampleRate = audioContext.sampleRate;
            mediaStreamSource = audioContext.createMediaStreamSource(stream);
            processor = audioContext.createScriptProcessor(4096, 1, 1);
            
            recordingChunks = [];
            
            processor.onaudioprocess = function(e) {
                const inputData = e.inputBuffer.getChannelData(0);
                recordingChunks.push(new Float32Array(inputData));
            };
            
            mediaStreamSource.connect(processor);
            processor.connect(audioContext.destination);

            // UI Updates
            isRecording = true;
            recordBtn.classList.add('recording');
            recordText.textContent = "Stop Recording";
            recordingIndicator.classList.remove('hidden');
            resultContainer.classList.add('hidden');
            
            startTime = Date.now();
            timerInterval = setInterval(() => {
                const elapsed = Math.floor((Date.now() - startTime) / 1000);
                const mins = String(Math.floor(elapsed / 60)).padStart(2, '0');
                const secs = String(elapsed % 60).padStart(2, '0');
                timerText.textContent = `${mins}:${secs}`;
            }, 1000);

        } catch (e) {
            alert("Microphone access denied or not available on this domain.");
            console.error(e);
        }
    } else {
        // Stop recording
        isRecording = false;
        processor.disconnect();
        mediaStreamSource.disconnect();
        audioContext.close();
        clearInterval(timerInterval);
        
        recordBtn.classList.remove('recording');
        recordText.textContent = "Record Voice";
        recordingIndicator.classList.add('hidden');
        timerText.textContent = "00:00";
        
        let totalLength = 0;
        for (let chunk of recordingChunks) totalLength += chunk.length;
        
        let mergedData = new Float32Array(totalLength);
        let offset = 0;
        for (let chunk of recordingChunks) {
            mergedData.set(chunk, offset);
            offset += chunk.length;
        }
        
        const blob = encodeWAV(mergedData, sampleRate);
        const file = new File([blob], "live_recording.wav", { type: "audio/wav" });
        
        // Auto-submit to prediction (Bypass mode)
        processAudioFile(file, "microphone");
    }
}

if (recordBtn) recordBtn.addEventListener('click', toggleRecording);

// 3. File Upload Logic
fileInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
        fileName.textContent = e.target.files[0].name;
    } else {
        fileName.textContent = "Click to upload audio file";
    }
});

form.addEventListener('submit', (e) => {
    e.preventDefault();
    const file = fileInput.files[0];
    if (!file) return;
    processAudioFile(file, "upload");
});

// 4. API Submission
async function processAudioFile(file, source="upload") {
    submitBtn.disabled = true;
    btnText.textContent = "Analyzing...";
    loader.style.display = "block";
    resultContainer.classList.remove('show');
    
    // Simulate real delay for visual effect
    await new Promise(r => setTimeout(r, 600));

    const formData = new FormData();
    formData.append('audio', file);
    formData.append('source', source);

    try {
        const response = await fetch('/predict', {
            method: 'POST',
            body: formData
        });
        
        const data = await response.json();
        
        if (response.ok) {
            showResult(data.result, data.confidence || 0.9);
        } else {
            showError(data.error);
        }
    } catch (error) {
        showError(error.message);
    } finally {
        submitBtn.disabled = false;
        btnText.textContent = "Analyze Uploaded Audio";
        loader.style.display = "none";
    }
}

// 5. Result Rendering
function showResult(result, confidence) {
    resultContainer.classList.remove('hidden');
    setTimeout(() => resultContainer.classList.add('show'), 10);
    
    resultLabel.textContent = result.toUpperCase();
    resultLabel.className = '';
    
    const isFake = result.toLowerCase() === 'fake';
    const color = isFake ? 'var(--fake-color)' : 'var(--real-color)';
    
    resultLabel.classList.add(isFake ? 'result-fake' : 'result-real');
    
    confBarBg.classList.remove('hidden');
    confBarFill.style.background = color;
    confBarFill.style.width = '0%';
    setTimeout(() => {
        confBarFill.style.width = `${(confidence * 100).toFixed(1)}%`;
    }, 100);
    
    resultMessage.textContent = `${(confidence * 100).toFixed(1)}% confidence`;
}

function showError(msg) {
    resultContainer.classList.remove('hidden');
    setTimeout(() => resultContainer.classList.add('show'), 10);
    resultLabel.textContent = "Error";
    resultLabel.className = '';
    resultLabel.style.color = '#ffaa00';
    confBarBg.classList.add('hidden');
    resultMessage.textContent = msg;
}
