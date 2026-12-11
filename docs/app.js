// ObjectGuide AI Live - 100% On-Device YOLOv8n (ONNX Runtime Web) + Live Camera + Indonesian Voice
(() => {
  const video = document.getElementById("video");
  const overlay = document.getElementById("overlay");
  const ctx = overlay.getContext("2d");
  const statusBadge = document.getElementById("statusBadge");
  const speechBanner = document.getElementById("speechBanner");
  const hud = document.getElementById("hud");

  const btnToggleLive = document.getElementById("btnToggleLive");
  const btnVoiceAsk = document.getElementById("btnVoiceAsk");
  const btnRepeat = document.getElementById("btnRepeat");
  const btnMute = document.getElementById("btnMute");
  const btnSwitchCam = document.getElementById("btnSwitchCam");

  const confSlider = document.getElementById("confSlider");
  const confVal = document.getElementById("confVal");
  const cooldownSlider = document.getElementById("cooldownSlider");
  const cooldownVal = document.getElementById("cooldownVal");
  const chkProximity = document.getElementById("chkProximity");
  const chkIndoor = document.getElementById("chkIndoor");

  const prepCanvas = document.createElement("canvas");
  const prepCtx = prepCanvas.getContext("2d", { willReadFrequently: true });

  let session = null;
  let modelMeta = null;
  let allowedSet = null;
  let inputName = "images";
  let inputSize = 320;
  let running = false;
  let autoSpeak = true;
  let lastSpokenText = "";
  let lastSpokenSignature = "";
  let lastSpokenTime = 0;
  let latestDetections = [];
  let lastObjectClass = null;
  let streamRef = null;
  let rearCameras = [];
  let currentCamIdx = 0;

  // Bersihkan cache Service Worker lama agar versi v4 selalu aktif
  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("./sw.js?v=3").then((reg) => reg.update()).catch(() => {});
  }

  confSlider.addEventListener("input", () => {
    confVal.textContent = Number(confSlider.value).toFixed(2);
  });
  cooldownSlider.addEventListener("input", () => {
    cooldownVal.textContent = `${Number(cooldownSlider.value).toFixed(1)} dtk`;
  });

  function setStatus(text, bannerText = null) {
    statusBadge.textContent = text;
    if (bannerText !== null) speechBanner.textContent = bannerText;
  }

  function speakIndonesian(text, force = false) {
    if (!text) return;
    lastSpokenText = text;
    speechBanner.textContent = text;
    if (!("speechSynthesis" in window)) return;
    if (!force && !autoSpeak) return;

    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    utter.lang = "id-ID";
    utter.rate = 1.02;
    utter.pitch = 1.0;

    const voices = window.speechSynthesis.getVoices();
    const idVoice = voices.find((v) => v.lang && v.lang.toLowerCase().startsWith("id"));
    if (idVoice) utter.voice = idVoice;

    window.speechSynthesis.speak(utter);
  }

  function classifyDirection(cxRatio) {
    if (cxRatio < 1 / 3) return { key: "kiri", phrase: "di sebelah kiri" };
    if (cxRatio <= 2 / 3) return { key: "tengah", phrase: "di tengah" };
    return { key: "kanan", phrase: "di sebelah kanan" };
  }

  function classifyProximity(wRatio, hRatio) {
    const areaRatio = wRatio * hRatio;
    const score = Math.max(hRatio, Math.sqrt(areaRatio));
    if (score >= 0.55) return { key: "sangat_dekat", phrase: "sangat dekat", priority: 3 };
    if (score >= 0.35) return { key: "dekat", phrase: "dekat", priority: 2 };
    if (score >= 0.18) return { key: "sedang", phrase: "jarak sedang", priority: 1 };
    return { key: "jauh", phrase: "agak jauh", priority: 0 };
  }

  function joinId(items) {
    if (items.length === 0) return "";
    if (items.length === 1) return items[0];
    if (items.length === 2) return `${items[0]} dan ${items[1]}`;
    return `${items.slice(0, -1).join(", ")}, dan ${items[items.length - 1]}`;
  }

  function selectPrimaryObject(dets) {
    if (!dets.length) return null;
    let best = dets[0];
    let bestScore = -1;
    for (const d of dets) {
      const centrality = 1.0 - Math.min(1.0, Math.abs(d.cxRatio - 0.5) * 2.0);
      const area = d.wRatio * d.hRatio;
      const sc = area * 2.0 + centrality * 0.6 + d.conf * 0.4;
      if (sc > bestScore) {
        bestScore = sc;
        best = d;
      }
    }
    return best;
  }

  function buildLiveNarration(dets) {
    if (!dets.length) return "";
    // Prioritaskan objek paling dekat lalu confidence tertinggi (maks 3 agar kalimat singkat & jelas)
    const sorted = [...dets].sort((a, b) => {
      if (b.prox.priority !== a.prox.priority) return b.prox.priority - a.prox.priority;
      return b.conf - a.conf;
    });
    const top = sorted.slice(0, 3);
    const useProx = chkProximity.checked;

    const parts = top.map((d) => {
      if (useProx) return `${d.nameId} ${d.prox.phrase} ${d.dir.phrase}`;
      return `${d.nameId} ${d.dir.phrase}`;
    });

    const hasVeryClose = useProx && top.some((d) => d.prox.key === "sangat_dekat");
    const prefix = hasVeryClose ? "Hati-hati, ada " : "Di depan Anda ada ";
    return `${prefix}${joinId(parts)}.`;
  }

  function computeIoU(a, b) {
    const x1 = Math.max(a.x1, b.x1);
    const y1 = Math.max(a.y1, b.y1);
    const x2 = Math.min(a.x2, b.x2);
    const y2 = Math.min(a.y2, b.y2);
    const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
    const areaA = Math.max(0, a.x2 - a.x1) * Math.max(0, a.y2 - a.y1);
    const areaB = Math.max(0, b.x2 - b.x1) * Math.max(0, b.y2 - b.y1);
    return inter / (areaA + areaB - inter + 1e-6);
  }

  function applyNMS(boxes, iouThreshold = 0.45) {
    boxes.sort((a, b) => b.conf - a.conf);
    const kept = [];
    for (const box of boxes) {
      let suppress = false;
      for (const k of kept) {
        const iou = computeIoU(k, box);
        if ((k.classId === box.classId && iou > iouThreshold) || iou > 0.60) {
          suppress = true;
          break;
        }
      }
      if (!suppress) kept.push(box);
    }
    return kept;
  }

  function preprocessFrame() {
    const vw = video.videoWidth;
    const vh = video.videoHeight;
    const scale = Math.min(inputSize / vw, inputSize / vh);
    const nw = Math.round(vw * scale);
    const nh = Math.round(vh * scale);
    const padX = Math.floor((inputSize - nw) / 2);
    const padY = Math.floor((inputSize - nh) / 2);

    prepCanvas.width = inputSize;
    prepCanvas.height = inputSize;
    prepCtx.fillStyle = "#727272";
    prepCtx.fillRect(0, 0, inputSize, inputSize);
    prepCtx.drawImage(video, 0, 0, vw, vh, padX, padY, nw, nh);

    const imgData = prepCtx.getImageData(0, 0, inputSize, inputSize).data;
    const sizeSq = inputSize * inputSize;
    const floatData = new Float32Array(3 * sizeSq);
    for (let i = 0; i < sizeSq; i++) {
      floatData[i] = imgData[i * 4] / 255.0;
      floatData[i + sizeSq] = imgData[i * 4 + 1] / 255.0;
      floatData[i + 2 * sizeSq] = imgData[i * 4 + 2] / 255.0;
    }
    return {
      tensor: new ort.Tensor("float32", floatData, [1, 3, inputSize, inputSize]),
      scale,
      padX,
      padY,
      vw,
      vh,
    };
  }

  function decodeYoloV8(outputTensor, prep, confThresh) {
    const data = outputTensor.data;
    const dims = outputTensor.dims; // [1, 4 + nc, num_anchors]
    const numChannels = dims[1];
    const numAnchors = dims[2];
    const numClasses = numChannels - 4;
    const classes = modelMeta.classes;
    const rawBoxes = [];

    for (let a = 0; a < numAnchors; a++) {
      let bestCls = -1;
      let bestConf = confThresh;
      const useIndoor = Boolean(chkIndoor && chkIndoor.checked && allowedSet);
      for (let c = 0; c < numClasses; c++) {
        if (useIndoor && !allowedSet.has(c)) continue;
        const score = data[(4 + c) * numAnchors + a];
        if (score > bestConf) {
          bestConf = score;
          bestCls = c;
        }
      }
      if (bestCls === -1) continue;

      const cx = data[0 * numAnchors + a];
      const cy = data[1 * numAnchors + a];
      const bw = data[2 * numAnchors + a];
      const bh = data[3 * numAnchors + a];

      const x1 = Math.max(0, (cx - bw / 2 - prep.padX) / prep.scale);
      const y1 = Math.max(0, (cy - bh / 2 - prep.padY) / prep.scale);
      const x2 = Math.min(prep.vw, (cx + bw / 2 - prep.padX) / prep.scale);
      const y2 = Math.min(prep.vh, (cy + bh / 2 - prep.padY) / prep.scale);

      const meta = classes[bestCls] || { name: `cls_${bestCls}`, name_id: `objek_${bestCls}` };
      const cxRatio = ((x1 + x2) / 2) / prep.vw;
      const wRatio = (x2 - x1) / prep.vw;
      const hRatio = (y2 - y1) / prep.vh;

      rawBoxes.push({
        classId: bestCls,
        className: meta.name,
        nameId: meta.name_id,
        conf: bestConf,
        x1, y1, x2, y2,
        cxRatio,
        wRatio,
        hRatio,
        dir: classifyDirection(cxRatio),
        prox: classifyProximity(wRatio, hRatio),
      });
    }
    return applyNMS(rawBoxes, 0.45);
  }

  function drawDetections(dets, vw, vh) {
    if (overlay.width !== vw || overlay.height !== vh) {
      overlay.width = vw;
      overlay.height = vh;
    }
    ctx.clearRect(0, 0, vw, vh);
    ctx.lineWidth = Math.max(3, Math.round(vw / 180));
    const fontSize = Math.max(16, Math.round(vw / 28));
    ctx.font = `700 ${fontSize}px system-ui, sans-serif`;

    for (const d of dets) {
      const color = d.prox.key === "sangat_dekat" ? "#EF4444" : "#38BDF8";
      ctx.strokeStyle = color;
      ctx.strokeRect(d.x1, d.y1, d.x2 - d.x1, d.y2 - d.y1);

      const label = chkProximity.checked
        ? `${d.nameId} (${d.dir.key}, ${d.prox.phrase}) ${Math.round(d.conf * 100)}%`
        : `${d.nameId} (${d.dir.key}) ${Math.round(d.conf * 100)}%`;

      const textW = ctx.measureText(label).width + 14;
      const textH = fontSize + 10;
      const ty = Math.max(0, d.y1 - textH);

      ctx.fillStyle = color;
      ctx.fillRect(d.x1, ty, textW, textH);
      ctx.fillStyle = "#0B1120";
      ctx.fillText(label, d.x1 + 7, ty + fontSize);
    }
  }

  async function detectionLoop() {
    if (!running) return;
    try {
      if (video.readyState >= 2 && video.videoWidth > 0 && video.videoHeight > 0) {
        const t0 = performance.now();
        const prep = preprocessFrame();
        const feeds = { [inputName]: prep.tensor };
        const results = await session.run(feeds);
        const outTensor = results[session.outputNames[0]];
        const dets = decodeYoloV8(outTensor, prep, Number(confSlider.value));
        const inferMs = performance.now() - t0;

        latestDetections = dets;
        const primary = selectPrimaryObject(dets);
        if (primary) lastObjectClass = primary.className;

        drawDetections(dets, prep.vw, prep.vh);
        const fps = inferMs > 0 ? (1000 / inferMs).toFixed(1) : "--";
        hud.textContent = `v5 YOLOv8s | FPS: ${fps} | ${inferMs.toFixed(0)} ms | Objek: ${dets.length}`;

        // Auto-speak dengan anti-spam signature + cooldown
        if (autoSpeak && dets.length > 0) {
          const sig = dets
            .slice(0, 3)
            .map((d) => `${d.className}:${d.dir.key}:${d.prox.key}`)
            .sort()
            .join("|");
          const now = Date.now();
          const cooldownMs = Number(cooldownSlider.value) * 1000;
          if ((sig !== lastSpokenSignature && now - lastSpokenTime > 1800) || now - lastSpokenTime >= cooldownMs) {
            const sentence = buildLiveNarration(dets);
            lastSpokenSignature = sig;
            lastSpokenTime = now;
            speakIndonesian(sentence, false);
          }
        }
      } else {
        hud.textContent = `v5 YOLOv8s | Menunggu video (${video.videoWidth}x${video.videoHeight})...`;
      }
    } catch (err) {
      hud.textContent = `v5 ERR: ${err.message || err}`;
      speechBanner.textContent = `Error deteksi: ${err.message || err}`;
      console.error(err);
    }
    if (running) {
      setTimeout(detectionLoop, 40);
    }
  }

  async function refreshRearCameras() {
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      const vids = devices.filter((d) => d.kind === "videoinput");
      const backs = vids.filter((d) => /back|rear|environment|belakang/i.test(d.label));
      rearCameras = backs.length ? backs : vids;
      if (btnSwitchCam) {
        btnSwitchCam.textContent = `Ganti Lensa Kamera (${currentCamIdx + 1}/${Math.max(1, rearCameras.length)})`;
      }
    } catch (_) {}
  }

  async function startCameraAndLive(selectedDeviceId = null) {
    try {
      if (streamRef) {
        streamRef.getTracks().forEach((t) => t.stop());
        streamRef = null;
      }
      const videoConstraints = selectedDeviceId
        ? { deviceId: { exact: selectedDeviceId }, width: { ideal: 640 }, height: { ideal: 480 } }
        : { facingMode: { ideal: "environment" }, width: { ideal: 640 }, height: { ideal: 480 } };

      streamRef = await navigator.mediaDevices.getUserMedia({
        video: videoConstraints,
        audio: false,
      });
      await refreshRearCameras();
      video.srcObject = streamRef;
      await video.play();
      running = true;
      btnToggleLive.textContent = "Jeda Deteksi Live";
      btnToggleLive.classList.add("running");
      setStatus("LIVE ON-DEVICE");
      speakIndonesian("Deteksi kamera langsung aktif.", true);
      setTimeout(detectionLoop, 100);
    } catch (err) {
      setStatus("Kamera ditolak", `Gagal membuka kamera belakang: ${err.message}`);
    }
  }

  function stopCameraAndLive() {
    running = false;
    if (streamRef) {
      streamRef.getTracks().forEach((t) => t.stop());
      streamRef = null;
    }
    btnToggleLive.textContent = "Mulai Deteksi Live";
    btnToggleLive.classList.remove("running");
    setStatus("Siap (Dijeda)");
    ctx.clearRect(0, 0, overlay.width, overlay.height);
  }

  // On-device Voice Q&A (4 intent + disambiguasi "itu")
  function resolveObjectFromQuery(normText) {
    for (const c of modelMeta.classes) {
      const syns = [c.name, c.name_id, ...(c.synonyms_id || [])]
        .map((s) => s.toLowerCase())
        .sort((a, b) => b.length - a.length);
      for (const s of syns) {
        if (normText.includes(s)) return c;
      }
    }
    return null;
  }

  function answerSpokenQuestion(rawText) {
    const norm = rawText.toLowerCase().replace(/[^\w\s]/g, " ").replace(/\bdimana\b/g, "di mana").trim();
    let target = resolveObjectFromQuery(norm);
    let disambiguated = false;

    const isFunc = /(fungsi|kegunaan|gunanya|untuk apa|buat apa|manfaat|apa itu)/.test(norm);
    const isCount = /(berapa|jumlah|hitung|total)/.test(norm);
    const isFind = /(di mana|letak|posisi|sebelah mana|cari|temukan)/.test(norm);
    const hasPronoun = /\b(itu|tersebut|tadi|ini)\b/.test(norm);

    if (!target && (isFunc || isFind || hasPronoun)) {
      const fallbackCls = lastObjectClass || (selectPrimaryObject(latestDetections)?.className ?? null);
      if (fallbackCls) {
        target = modelMeta.classes.find((c) => c.name === fallbackCls) || null;
        disambiguated = Boolean(target);
      }
    }

    if (isFunc) {
      if (target && modelMeta.knowledge_base[target.name]) {
        const info = modelMeta.knowledge_base[target.name];
        const prefix = disambiguated ? `Maksud Anda ${info.nama_id}. ` : "";
        return `${prefix}${info.nama_id} ${info.fungsi} Tips aman: ${info.tips_aman}`;
      }
      return "Maaf, saya belum mengenali objek yang Anda tanyakan fungsinya.";
    }

    if (isCount) {
      if (target) {
        const n = latestDetections.filter((d) => d.className === target.name).length;
        return n > 0
          ? `Saya mendeteksi ${n} ${target.name_id} di depan Anda.`
          : `Saya tidak melihat ${target.name_id} di depan Anda.`;
      }
      if (!latestDetections.length) return "Tidak ada objek yang terdeteksi di depan Anda.";
      return `Total ada ${latestDetections.length} objek terdeteksi di depan Anda.`;
    }

    if (isFind && target) {
      const matched = latestDetections.filter((d) => d.className === target.name);
      if (!matched.length) return `Maaf, ${target.name_id} tidak terlihat di depan Anda saat ini.`;
      const first = matched[0];
      return chkProximity.checked
        ? `${target.name_id} berada ${first.dir.phrase}, posisinya ${first.prox.phrase}.`
        : `${target.name_id} berada ${first.dir.phrase}.`;
    }

    return latestDetections.length
      ? buildLiveNarration(latestDetections)
      : "Saat ini tidak ada objek target yang terlihat di depan kamera.";
  }

  function startVoiceQuestion() {
    const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRec) {
      speakIndonesian("Browser ini belum mendukung pengenalan suara langsung. Gunakan Chrome di Android.", true);
      return;
    }
    const rec = new SpeechRec();
    rec.lang = "id-ID";
    rec.interimResults = false;
    rec.maxAlternatives = 1;

    setStatus("Mendengarkan...", "Silakan ucapkan pertanyaan Anda...");
    rec.onresult = (ev) => {
      const transcript = ev.results[0][0].transcript;
      const ans = answerSpokenQuestion(transcript);
      setStatus(running ? "LIVE ON-DEVICE" : "Siap");
      speakIndonesian(ans, true);
    };
    rec.onerror = () => {
      setStatus(running ? "LIVE ON-DEVICE" : "Siap", "Suara tidak tertangkap, silakan coba lagi.");
    };
    rec.start();
  }

  btnToggleLive.addEventListener("click", () => {
    if (running) stopCameraAndLive();
    else startCameraAndLive();
  });
  btnVoiceAsk.addEventListener("click", startVoiceQuestion);
  btnRepeat.addEventListener("click", () => {
    if (lastSpokenText) speakIndonesian(lastSpokenText, true);
  });
  if (btnSwitchCam) {
    btnSwitchCam.addEventListener("click", async () => {
      await refreshRearCameras();
      if (rearCameras.length <= 1) {
        speakIndonesian("Hanya satu lensa kamera yang terdeteksi oleh browser.", true);
        return;
      }
      currentCamIdx = (currentCamIdx + 1) % rearCameras.length;
      const chosen = rearCameras[currentCamIdx];
      btnSwitchCam.textContent = `Ganti Lensa Kamera (${currentCamIdx + 1}/${rearCameras.length})`;
      await startCameraAndLive(chosen.deviceId);
    });
  }

  btnMute.addEventListener("click", () => {
    autoSpeak = !autoSpeak;
    btnMute.textContent = autoSpeak ? "Suara Otomatis: AKTIF" : "Suara Otomatis: NONAKTIF";
    if (!autoSpeak && "speechSynthesis" in window) window.speechSynthesis.cancel();
  });

  async function init() {
    try {
      const resp = await fetch(`./models/model_meta.json?t=${Date.now()}`);
      if (!resp.ok) throw new Error("model_meta.json belum ditemukan. Jalankan scripts/export_onnx_for_mobile.py dulu.");
      modelMeta = await resp.json();
      inputSize = Number(modelMeta.imgsz || 416);
      allowedSet = Array.isArray(modelMeta.allowed_class_ids)
        ? new Set(modelMeta.allowed_class_ids)
        : null;

      setStatus("Memuat ONNX...", "Mengunduh model YOLOv8n ke memori HP (hanya sekali)...");
      ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.simd = true;
      session = await ort.InferenceSession.create(`./${modelMeta.model_file}?t=${Date.now()}`, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });
      inputName = session.inputNames[0];

      btnToggleLive.disabled = false;
      btnVoiceAsk.disabled = false;
      btnRepeat.disabled = false;
      setStatus("Siap (On-Device)", "Model YOLOv8n siap di HP Anda. Tekan Mulai Deteksi Live.");
    } catch (err) {
      setStatus("Error Model", `Gagal memuat model ONNX: ${err.message}`);
    }
  }

  init();
})();
