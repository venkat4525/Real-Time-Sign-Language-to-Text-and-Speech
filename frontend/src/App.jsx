import React, { useState, useEffect, useRef, useCallback } from 'react';
import { Holistic, POSE_CONNECTIONS, HAND_CONNECTIONS } from '@mediapipe/holistic';
import { drawConnectors, drawLandmarks } from '@mediapipe/drawing_utils';
import './styles/App.css';

const WS_URL = 'ws://localhost:8000/ws/predict';
const API_BASE = 'http://localhost:8000';

/**
 * Build raw 543 MediaPipe Holistic landmarks (face 468 + leftHand 21 + pose 33 + rightHand 21)
 * flattened to 1629 floats, matching Kaggle asl-signs / TFLite InputNet layout.
 * Undetected points are 0.0 (converted to NaN on backend for InputNet normalization).
 */
function buildHolistic543Vector(results) {
  const vec = new Array(543 * 3).fill(0.0);

  if (results.faceLandmarks) {
    for (let i = 0; i < 468 && i < results.faceLandmarks.length; i++) {
      const lm = results.faceLandmarks[i];
      vec[i * 3] = lm.x;
      vec[i * 3 + 1] = lm.y;
      vec[i * 3 + 2] = lm.z;
    }
  }
  if (results.leftHandLandmarks) {
    for (let i = 0; i < 21 && i < results.leftHandLandmarks.length; i++) {
      const lm = results.leftHandLandmarks[i];
      const base = (468 + i) * 3;
      vec[base] = lm.x;
      vec[base + 1] = lm.y;
      vec[base + 2] = lm.z;
    }
  }
  if (results.poseLandmarks) {
    for (let i = 0; i < 33 && i < results.poseLandmarks.length; i++) {
      const lm = results.poseLandmarks[i];
      const base = (489 + i) * 3;
      vec[base] = lm.x;
      vec[base + 1] = lm.y;
      vec[base + 2] = lm.z;
    }
  }
  if (results.rightHandLandmarks) {
    for (let i = 0; i < 21 && i < results.rightHandLandmarks.length; i++) {
      const lm = results.rightHandLandmarks[i];
      const base = (522 + i) * 3;
      vec[base] = lm.x;
      vec[base + 1] = lm.y;
      vec[base + 2] = lm.z;
    }
  }
  return vec;
}

export default function App() {
  // Connection & Hardware State
  const [connected, setConnected] = useState(false);
  const [engineType, setEngineType] = useState('checking...');
  const [cameraActive, setCameraActive] = useState(false);
  const [showOverlay, setShowOverlay] = useState(true);
  const [autoSpeak, setAutoSpeak] = useState(true);
  const [selectedLang, setSelectedLang] = useState('en');

  // Prediction State
  const [majorityGloss, setMajorityGloss] = useState('IDLE');
  const [confidence, setConfidence] = useState(0.0);
  const [voteRatio, setVoteRatio] = useState(0.0);
  const [isValid, setIsValid] = useState(false);
  const [accumulatedGlosses, setAccumulatedGlosses] = useState([]);
  const [formedSentence, setFormedSentence] = useState('');
  const [latencyMs, setLatencyMs] = useState(0);
  const [fps, setFps] = useState(0);
  const [isSpeaking, setIsSpeaking] = useState(false);
  const [continuousMode, setContinuousMode] = useState(true);
  const [recognitionMode, setRecognitionMode] = useState('basic');
  const [capturing, setCapturing] = useState(false);
  const [captureProgress, setCaptureProgress] = useState(0);
  const [top3, setTop3] = useState([]);

  // Refs
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const wsRef = useRef(null);
  const animFrameRef = useRef(null);
  const holisticRef = useRef(null);
  const showOverlayRef = useRef(showOverlay);
  const continuousModeRef = useRef(continuousMode);
  const recognitionModeRef = useRef(recognitionMode);
  const capturingRef = useRef(capturing);
  const autoSpeakRef = useRef(autoSpeak);
  const selectedLangRef = useRef(selectedLang);
  const captureBufferRef = useRef([]);
  const lastFrameTimeRef = useRef(Date.now());
  const lastSendTimeRef = useRef(0);
  const processingRef = useRef(false);

  useEffect(() => {
    showOverlayRef.current = showOverlay;
  }, [showOverlay]);

  useEffect(() => {
    continuousModeRef.current = continuousMode;
  }, [continuousMode]);

  useEffect(() => {
    recognitionModeRef.current = recognitionMode;
  }, [recognitionMode]);

  useEffect(() => {
    capturingRef.current = capturing;
  }, [capturing]);

  useEffect(() => {
    autoSpeakRef.current = autoSpeak;
  }, [autoSpeak]);

  useEffect(() => {
    selectedLangRef.current = selectedLang;
  }, [selectedLang]);

  const speakText = useCallback((text, langCode = 'en') => {
    if (!text) return;
    if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
      try {
        window.speechSynthesis.cancel();
        const utter = new SpeechSynthesisUtterance(text);
        utter.lang = langCode === 'ta' ? 'ta-IN' : langCode === 'hi' ? 'hi-IN' : 'en-US';
        utter.rate = 1.0;
        utter.onstart = () => setIsSpeaking(true);
        utter.onend = () => setIsSpeaking(false);
        utter.onerror = () => setIsSpeaking(false);
        window.speechSynthesis.speak(utter);
        return;
      } catch (e) {
        console.warn('Browser speechSynthesis failed, falling back to backend TTS:', e);
      }
    }
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(
        JSON.stringify({
          action: 'speak',
          text,
          lang: langCode,
        })
      );
    } else {
      fetch(`${API_BASE}/api/speak`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text, lang: langCode }),
      }).catch((err) => console.error('REST speak error:', err));
    }
  }, []);

  // ================================================================ //
  // 1. Check Backend Engine Status                                   //
  // ================================================================ //
  useEffect(() => {
    fetch(`${API_BASE}/`)
      .then((r) => r.json())
      .then((info) => setEngineType(info.engine || 'unknown'))
      .catch(() => setEngineType('offline'));
  }, [connected]);

  // ================================================================ //
  // 2. WebSocket Connection Management                               //
  // ================================================================ //
  const connectWebSocket = useCallback(() => {
    try {
      const ws = new WebSocket(WS_URL);
      wsRef.current = ws;

      ws.onopen = () => setConnected(true);

      ws.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data);
          if (data.majority_gloss !== undefined) {
            setMajorityGloss(data.majority_gloss || 'IDLE');
            setConfidence(data.majority_confidence || 0.0);
            setVoteRatio(data.vote_ratio || 0.0);
            setIsValid(data.is_valid || false);
            setAccumulatedGlosses(data.accumulated_glosses || []);
            setFormedSentence(data.formed_sentence || '');
            setLatencyMs(data.latency_ms || 0);
            if (!(typeof window !== 'undefined' && 'speechSynthesis' in window)) {
              setIsSpeaking(data.is_speaking || false);
            }
            if (data.new_gloss_added && autoSpeakRef.current) {
              speakText(data.new_gloss_added, selectedLangRef.current);
            }
          }
        } catch (e) {
          console.error('[WebSocket] Parse error:', e);
        }
      };

      ws.onclose = () => {
        setConnected(false);
        setTimeout(connectWebSocket, 2000);
      };

      ws.onerror = () => ws.close();
    } catch (e) {
      setTimeout(connectWebSocket, 2000);
    }
  }, []);

  useEffect(() => {
    connectWebSocket();
    return () => {
      if (wsRef.current) wsRef.current.close();
    };
  }, [connectWebSocket]);

  // ================================================================ //
  // 3. Real MediaPipe Holistic Initialization                        //
  // ================================================================ //
  useEffect(() => {
    const holistic = new Holistic({
      locateFile: (file) =>
        `https://cdn.jsdelivr.net/npm/@mediapipe/holistic/${file}`,
    });

    holistic.setOptions({
      modelComplexity: 1,
      smoothLandmarks: true,
      enableSegmentation: false,
      refineFaceLandmarks: false,
      minDetectionConfidence: 0.5,
      minTrackingConfidence: 0.5,
    });

    holistic.onResults((results) => {
      const canvas = canvasRef.current;
      const video = videoRef.current;
      if (!canvas || !video) return;

      canvas.width = video.videoWidth || 640;
      canvas.height = video.videoHeight || 480;
      const ctx = canvas.getContext('2d');
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      // Draw real MediaPipe pose & hand landmarks if enabled
      if (showOverlayRef.current) {
        if (results.poseLandmarks) {
          drawConnectors(ctx, results.poseLandmarks, POSE_CONNECTIONS, {
            color: '#06b6d4',
            lineWidth: 2,
          });
          drawLandmarks(ctx, results.poseLandmarks, {
            color: '#38bdf8',
            lineWidth: 1,
            radius: 3,
          });
        }
        if (results.leftHandLandmarks) {
          drawConnectors(ctx, results.leftHandLandmarks, HAND_CONNECTIONS, {
            color: '#059669',
            lineWidth: 3,
          });
          drawLandmarks(ctx, results.leftHandLandmarks, {
            color: '#10b981',
            lineWidth: 1,
            radius: 3,
          });
        }
        if (results.rightHandLandmarks) {
          drawConnectors(ctx, results.rightHandLandmarks, HAND_CONNECTIONS, {
            color: '#e11d48',
            lineWidth: 3,
          });
          drawLandmarks(ctx, results.rightHandLandmarks, {
            color: '#f43f5e',
            lineWidth: 1,
            radius: 3,
          });
        }
      }

      // 1. Single-Sign Capture Mode (records 30 frames cleanly with zero looping)
      if (capturingRef.current) {
        const vector543 = buildHolistic543Vector(results);
        captureBufferRef.current.push(vector543);
        const count = captureBufferRef.current.length;
        setCaptureProgress(count);

        if (count >= 30) {
          const frames = captureBufferRef.current.slice(0, 30);
          captureBufferRef.current = [];
          capturingRef.current = false;
          setCapturing(false);
          setCaptureProgress(0);

          fetch(`${API_BASE}/api/predict_window`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ frames, mode: recognitionModeRef.current }),
          })
            .then((r) => r.json())
            .then((data) => {
              setMajorityGloss(data.gloss || 'IDLE');
              setConfidence(data.confidence || 0.0);
              setVoteRatio(1.0);
              setIsValid(data.gloss && data.gloss !== 'IDLE');
              setTop3(data.top3 || []);
              setAccumulatedGlosses(data.accumulated_glosses || []);
              setFormedSentence(data.formed_sentence || '');
              setLatencyMs(data.latency_ms || 0);
              if (data.gloss && data.gloss !== 'IDLE' && autoSpeakRef.current) {
                speakText(data.gloss, selectedLangRef.current);
              }
            })
            .catch((err) => console.error('Capture predict error:', err));
        }
        return;
      }

      // 2. Continuous WebSocket Streaming Mode (optional)
      if (!continuousModeRef.current) {
        return;
      }

      const hasHands = Boolean(
        results.leftHandLandmarks || results.rightHandLandmarks
      );

      if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
        const nowMs = Date.now();
        if (hasHands) {
          // Throttle WebSocket sends to ~15 FPS (66ms) to prevent frame queue lag
          if (nowMs - lastSendTimeRef.current >= 66) {
            lastSendTimeRef.current = nowMs;
            const vector543 = buildHolistic543Vector(results);
            wsRef.current.send(
              JSON.stringify({
                landmarks: vector543,
                mode: recognitionModeRef.current,
                timestamp: nowMs / 1000,
              })
            );
          }
        } else {
          setMajorityGloss('IDLE');
          setConfidence(0.0);
          setIsValid(false);
        }
      }
    });

    holisticRef.current = holistic;
    return () => {
      holistic.close();
    };
  }, []);

  // ================================================================ //
  // 4. Webcam Control & Frame Loop                                   //
  // ================================================================ //
  const startCamera = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } },
        audio: false,
      });
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
        setCameraActive(true);
      }
    } catch (err) {
      console.warn('Camera access not granted or unavailable:', err);
      setCameraActive(false);
    }
  };

  const stopCamera = () => {
    if (videoRef.current && videoRef.current.srcObject) {
      videoRef.current.srcObject.getTracks().forEach((track) => track.stop());
      videoRef.current.srcObject = null;
    }
    if (canvasRef.current) {
      const ctx = canvasRef.current.getContext('2d');
      ctx.clearRect(0, 0, canvasRef.current.width, canvasRef.current.height);
    }
    setCameraActive(false);
    setFps(0);
  };

  useEffect(() => {
    startCamera();
    return () => stopCamera();
  }, []);

  useEffect(() => {
    let active = true;
    const processLoop = async () => {
      if (!active) return;
      const video = videoRef.current;
      const holistic = holisticRef.current;

      if (cameraActive && video && holistic && video.readyState === 4 && !processingRef.current) {
        processingRef.current = true;
        try {
          const now = Date.now();
          const delta = (now - lastFrameTimeRef.current) / 1000;
          lastFrameTimeRef.current = now;
          if (delta > 0) setFps(Math.round(1 / delta));

          await holistic.send({ image: video });
        } catch (e) {
          // Ignore transient frame errors
        } finally {
          processingRef.current = false;
        }
      }
      animFrameRef.current = requestAnimationFrame(processLoop);
    };

    animFrameRef.current = requestAnimationFrame(processLoop);
    return () => {
      active = false;
      cancelAnimationFrame(animFrameRef.current);
    };
  }, [cameraActive]);

  // ================================================================ //
  // 5. User Actions & Audio Controls                                 //
  // ================================================================ //
  const handleSpeak = async () => {
    const textToSpeak = formedSentence || accumulatedGlosses.join(' ');
    if (!textToSpeak) return;
    speakText(textToSpeak, selectedLang);
  };

  const handleCaptureSign = () => {
    if (!cameraActive || capturing) return;
    captureBufferRef.current = [];
    setCaptureProgress(0);
    setCapturing(true);
  };

  const handleReset = async () => {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ action: 'reset' }));
    } else {
      fetch(`${API_BASE}/api/reset`, { method: 'POST' }).catch(() => {});
    }
    setAccumulatedGlosses([]);
    setFormedSentence('');
    setMajorityGloss('IDLE');
    setConfidence(0);
    setTop3([]);
  };

  const getConfidenceColor = (conf) => {
    if (conf >= 0.8) return '#10b981';
    if (conf >= 0.6) return '#f59e0b';
    return '#64748b';
  };

  return (
    <div className="app-container">
      {/* Header */}
      <header className="app-header">
        <div className="header-title-group">
          <h1>
            <span>🤟</span> Real-Time Sign Language to Text & Speech
          </h1>
          <p className="header-subtitle">
            Multimodal Dual-Stream (MediaPipe Holistic + CNN) with NLP & Regional TTS
          </p>
        </div>

        <div className="header-status-group">
          <div className={`status-badge ${connected ? 'connected' : 'disconnected'}`}>
            <span className="status-dot"></span>
            {connected ? 'WebSocket Live' : 'Disconnected'}
          </div>
          <div className="metric-pill">
            Model: <strong>{engineType}</strong>
          </div>
          <div className="metric-pill">
            Latency: <strong>{latencyMs.toFixed(0)} ms</strong>
          </div>
          <div className="metric-pill">
            FPS: <strong>{fps}</strong>
          </div>
        </div>
      </header>

      {/* Untrained Model Banner */}
      {engineType === 'untrained' && (
        <div
          style={{
            background: 'rgba(245, 158, 11, 0.12)',
            border: '1px solid rgba(245, 158, 11, 0.4)',
            color: '#fbbf24',
            padding: '12px 16px',
            borderRadius: '10px',
            marginBottom: '20px',
            fontSize: '0.9rem',
          }}
        >
          <strong>No trained model checkpoint loaded:</strong> Predictions will stay{' '}
          <code>IDLE</code> until you run{' '}
          <code>python src/data/extract_features.py</code> and{' '}
          <code>python src/train.py --mode stream_a</code>.
        </div>
      )}

      {/* Main Grid */}
      <main className="main-grid">
        {/* Left Column: Live Webcam & Real MediaPipe Overlay */}
        <div className="card video-card">
          <div className="card-title">
            <span>📹 Live Video Feed & Landmarks</span>
            <span style={{ fontSize: '0.8rem', color: cameraActive ? '#10b981' : '#f43f5e' }}>
              {cameraActive ? 'Camera Active' : 'Camera Off'}
            </span>
          </div>

          <div className="video-viewport">
            <video
              ref={videoRef}
              playsInline
              muted
              style={{
                display: cameraActive ? 'block' : 'none',
                transform: 'scaleX(-1)',
              }}
            />
            <canvas
              ref={canvasRef}
              style={{ transform: 'scaleX(-1)' }}
            />
            <div className="video-overlay-info">
              <span>Pose: Cyan</span>
              <span>L-Hand: Green</span>
              <span>R-Hand: Rose</span>
            </div>
          </div>

          <div className="video-controls">
            <label className="toggle-label">
              <input
                type="checkbox"
                checked={showOverlay}
                onChange={(e) => setShowOverlay(e.target.checked)}
              />
              Show Landmark Overlay
            </label>

            <label className="toggle-label">
              <input
                type="checkbox"
                checked={continuousMode}
                onChange={(e) => setContinuousMode(e.target.checked)}
              />
              Live Auto-Predict
            </label>

            <select
              className="select-input"
              style={{ padding: '6px 10px', fontSize: '0.8rem' }}
              value={recognitionMode}
              onChange={(e) => setRecognitionMode(e.target.value)}
            >
              <option value="basic">Basic Chart Signs (I LOVE YOU, HELLO, YES, NO...)</option>
              <option value="model">ML Model ({engineType})</option>
            </select>

            <button
              className="btn btn-primary"
              onClick={handleCaptureSign}
              disabled={!cameraActive || capturing}
            >
              {capturing ? `Capturing ${captureProgress}/30...` : '🎯 Capture 1 Sign'}
            </button>

            <button
              className="btn"
              onClick={cameraActive ? stopCamera : startCamera}
            >
              {cameraActive ? 'Turn Camera Off' : 'Turn Camera On'}
            </button>
          </div>
        </div>

        {/* Right Column: Prediction, NLP, and Voice */}
        <div className="controls-column">
          {/* Active Recognition Card */}
          <div className="card">
            <div className="card-title">
              <span>🎯 Active Prediction</span>
              <span style={{ fontSize: '0.8rem', color: isValid ? '#10b981' : '#94a3b8' }}>
                {isValid ? 'Valid Sign' : majorityGloss === 'IDLE' ? 'Rest / Idle' : 'Gating...'}
              </span>
            </div>

            <div className="current-sign-box">
              <span className={`current-gloss-text ${isValid ? 'active' : 'idle'}`}>
                {majorityGloss}
              </span>
              <span className="confidence-val">
                {(confidence * 100).toFixed(0)}%
              </span>
            </div>

            <div className="progress-track">
              <div
                className="progress-fill"
                style={{
                  width: `${Math.min(confidence * 100, 100)}%`,
                  backgroundColor: getConfidenceColor(confidence),
                }}
              />
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.75rem', color: '#64748b' }}>
              <span>Threshold: 65%</span>
              <span>Majority Vote Ratio: {(voteRatio * 100).toFixed(0)}%</span>
            </div>

            {top3.length > 0 && (
              <div style={{ marginTop: '10px', display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
                {top3.map((item, i) => (
                  <span
                    key={i}
                    style={{
                      fontSize: '0.75rem',
                      padding: '3px 8px',
                      borderRadius: '6px',
                      background: 'rgba(56, 189, 248, 0.12)',
                      color: '#38bdf8',
                    }}
                  >
                    #{i + 1} {item.gloss} ({(item.confidence * 100).toFixed(0)}%)
                  </span>
                ))}
              </div>
            )}
          </div>

          {/* Accumulated Signs Card */}
          <div className="card">
            <div className="card-title">
              <span>📝 Accumulated Sign Glosses</span>
              <button
                className="btn btn-danger"
                style={{ padding: '4px 10px', fontSize: '0.75rem' }}
                onClick={handleReset}
              >
                Clear
              </button>
            </div>

            <div className="gloss-chips-container">
              {accumulatedGlosses.length === 0 ? (
                <span className="empty-placeholder">Perform signs in front of the camera...</span>
              ) : (
                accumulatedGlosses.map((g, idx) => (
                  <span key={idx} className="gloss-chip">
                    {g}
                  </span>
                ))
              )}
            </div>
          </div>

          {/* Formed English Sentence Card */}
          <div className="card sentence-card">
            <div className="card-title" style={{ color: '#818cf8' }}>
              <span>💬 Translated English Sentence (NLP)</span>
            </div>

            <div className="sentence-display">
              {formedSentence || 'Waiting for sign sequence...'}
            </div>
          </div>

          {/* Audio Controls */}
          <div className="card">
            <div className="card-title">
              <span>🔊 Speech Synthesis (TTS)</span>
              {isSpeaking && <span style={{ color: '#10b981', fontSize: '0.8rem' }}>● Speaking...</span>}
            </div>

            <div className="controls-toolbar">
              <button
                className="btn btn-primary"
                onClick={handleSpeak}
                disabled={!formedSentence && accumulatedGlosses.length === 0}
              >
                <span>🔊</span> Speak Sentence
              </button>

              <select
                className="select-input"
                value={selectedLang}
                onChange={(e) => setSelectedLang(e.target.value)}
              >
                <option value="en">English (Offline pyttsx3 / gTTS)</option>
                <option value="ta">Tamil (தமிழ் - gTTS)</option>
                <option value="hi">Hindi (हिन्दी - gTTS)</option>
              </select>

              <label className="toggle-label" style={{ marginLeft: 'auto' }}>
                <input
                  type="checkbox"
                  checked={autoSpeak}
                  onChange={(e) => setAutoSpeak(e.target.checked)}
                />
                Auto-Speak on sign
              </label>
            </div>
          </div>
        </div>
      </main>
    </div>
  );
}
