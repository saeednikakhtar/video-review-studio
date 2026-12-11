"use strict";

const $ = id => document.getElementById(id);
const video = $("live-player");
const output = $("live-output");
const cameraButton = $("live-camera");
const error = $("live-error");
const capture = document.createElement("canvas");
const captureContext = capture.getContext("2d", { alpha: false });
const outputContext = output.getContext("2d");
let flow = null;
const flowCanvas = document.createElement("canvas");
const flowContext = flowCanvas.getContext("2d", { alpha: false, willReadFrequently: true });
const stage = $("live-stage"), fullscreen = $("live-fullscreen");
const assignmentClips = [...document.querySelectorAll("[data-clip]")];
const recordedFile = typeof recordingPlayback === "function" ? recordingPlayback() : null;
let fileUrl = video.getAttribute("src") || undefined;
let autoplaySource;
let pending, analysisAbort, callback, token, lastSubmitted = -Infinity;
let revision = 0;
let cameraStream, cameraRequest = 0, openingCamera = false;
let lastFlow = -Infinity, flowFrameId = 0, awaitingFlow = null, lastPainted = -1;
let presentedTime = null;
let queuedAnchor = null;
let lastAircraft = null;
let quickPass = true;
let lastDetailedSample = -Infinity;
let detectorReady = false, preparingPlayback = null;
let primingNativePlay = false;
let fileDetectionFailed = false;
let lastQualitySample, displayLoad = 0, nextFileSampleAt = 0;
let connectionFailures = 0;
const nativeFrames = typeof video.requestVideoFrameCallback === "function";
let transferFileFrames = typeof VideoFrame === "function" && typeof OffscreenCanvas === "function";
const labelWidths = new Map();
let lastOverlayEmpty = true;
let overlaySize;
if (typeof ResizeObserver === "function") {
  new ResizeObserver(([entry]) => { overlaySize = entry.contentRect; }).observe(video);
}
let fileReader = null;
let readerTime = null;
let fileTurnaround = .52;
let decoderLimited = false, decoderPressure = 0;
let decoderAnchorMisses = 0, decoderLeadMisses = 0, slowBufferedChecks = 0, readerOpenedAt = 0;
let bufferedSampleTime = null;
let frameAnchors = [], readyResults = [];
let lastDetectionTime = -Infinity;
const fileBufferStartup = 1150;
const fileFrameTolerance = .004;
const timestamp = seconds => `${Math.floor(seconds / 60)}:${(seconds % 60).toFixed(2).padStart(5, "0")}`;

function releaseReader() {
  const reader = fileReader;
  fileReader = null;
  readerTime = null;
  decoderAnchorMisses = decoderLeadMisses = slowBufferedChecks = 0;
  if (!reader) return;
  reader.pause();
  reader.removeAttribute("src");
  reader.load();
}

function fileLead() {
  return Math.max(.8,Math.min(1.1,fileTurnaround+.22)) * video.playbackRate;
}

function canBufferFile() {
  const pixels = video.videoWidth * video.videoHeight;
  return nativeFrames && fileUrl && !cameraStream && !document.hidden && !decoderLimited &&
    pixels > 0 && pixels <= 1920*1080 &&
    Number.isFinite(video.duration) && video.duration-video.currentTime > .4;
}

async function bufferFile(attempt, deadline = performance.now() + fileBufferStartup) {
  if (fileReader || !canBufferFile()) return;
  const source = fileUrl;
  const reader = document.createElement("video");
  fileReader = reader;
  readerOpenedAt = performance.now();
  reader.muted = reader.playsInline = true;
  reader.playbackRate = video.playbackRate;
  reader.src = source;
  const active = () => fileReader === reader && fileUrl === source && !document.hidden &&
    (attempt ? preparingPlayback === attempt : !video.paused && !video.seeking && !video.ended);
  const wait = () => new Promise(resolve => setTimeout(resolve,20));
  try {
    while (active() && reader.readyState < 1 && !reader.error && performance.now() < deadline) await wait();
    if (!active()) return;
    if (reader.readyState < 1 || reader.error) throw new Error();
    const start = video.currentTime;
    const target = Math.min(reader.duration-.04,start+fileLead());
    const position = attempt ? start : target;
    if (position > .02) reader.currentTime = position;
    const presented = (_, frame) => {
      if (fileReader !== reader) return;
      readerTime = frame.mediaTime;
      if (!video.paused && !video.seeking) {
        const lead = readerTime-(presentedTime ?? video.currentTime);
        const correction = Math.max(.9,Math.min(1.1,1+(fileLead()-lead)*.22));
        const desired = video.playbackRate * correction;
        if (Math.abs(reader.playbackRate-desired) > .025) reader.playbackRate = desired;
      }
      if (!reader.ended) reader.requestVideoFrameCallback(presented);
    };
    reader.requestVideoFrameCallback(presented);
    const started = reader.play();
    started.catch(() => { if (fileReader === reader) releaseReader(); });
    // Prime the hidden decoder only once, after Play. Its timeout never holds
    // the visible video while the detector is running.
    if (!attempt) return;
    while (active() && !reader.ended && (readerTime == null || readerTime < target)
           && performance.now() < deadline) await wait();
    if (active() && (readerTime == null || readerTime < start+.22*video.playbackRate)) releaseReader();
  } catch {
    if (fileReader === reader) releaseReader();
  }
}

async function connectDetector(warmup = false) {
  const warmupPath = recordedFile ? "/api/live?warmup=file" : "/api/live?warmup=1";
  const response = await fetch(warmup ? warmupPath : "/api/live", { cache: "no-store" });
  if (!response.ok) throw new Error("Live detection is unavailable. Reopen Video Review Studio.");
  const state = await response.json();
  token = state.token;
  detectorReady = state.ready !== false;
}

connectDetector(!$("library-list")).catch(() => { /* An active source retries the local connection. */ });

function message(text = "") {
  error.textContent = text;
  error.hidden = !text;
}

function cancelLoop() {
  if (callback == null) return;
  if (nativeFrames) video.cancelVideoFrameCallback(callback);
  else cancelAnimationFrame(callback);
  callback = null;
}

function resetPreview(keepPreparedRecording = false) {
  if (keepPreparedRecording !== true) recordedFile?.reset();
  revision++;
  analysisAbort?.abort();
  analysisAbort = null;
  pending = null;
  lastQualitySample = null;
  displayLoad = 0;
  decoderLimited = false;
  decoderPressure = 0;
  bufferedSampleTime = null;
  nextFileSampleAt = 0;
  connectionFailures = 0;
  lastSubmitted = -Infinity;
  lastFlow = -Infinity;
  awaitingFlow = null;
  queuedAnchor = null;
  frameAnchors = [];
  readyResults = [];
  lastDetectionTime = -Infinity;
  lastPainted = -1;
  presentedTime = null;
  lastAircraft = null;
  quickPass = true;
  lastDetailedSample = -Infinity;
  labelWidths.clear();
  lastOverlayEmpty = false;
  delete output.dataset.overlayTime;
  delete output.dataset.positionAge;
  flow?.postMessage({ type: "reset", generation: revision });
  output.hidden = true;
  $("live-position").textContent = "—";
}

function hideStaleOverlay() {
  output.hidden = true;
  delete output.dataset.positionAge;
}

function draw(tracks, time) {
  if (!video.videoWidth || !video.videoHeight) return;
  const nativeScale = Math.min(1,1440 / Math.max(video.videoWidth,video.videoHeight));
  const devicePixels = Math.min(1.5,window.devicePixelRatio || 1);
  const displayedScale = overlaySize?.width && overlaySize?.height ?
    devicePixels*Math.min(overlaySize.width/video.videoWidth,overlaySize.height/video.videoHeight) : nativeScale;
  const scale = Math.min(nativeScale,displayedScale);
  const width = Math.round(video.videoWidth * scale), height = Math.round(video.videoHeight * scale);
  if (output.width !== width) output.width = width;
  if (output.height !== height) output.height = height;
  const ctx = outputContext;
  if (tracks.length || !lastOverlayEmpty) ctx.clearRect(0, 0, width, height);
  lastOverlayEmpty = tracks.length === 0;
  const stroke = Math.max(2, Math.round(width / 365));
  const font = Math.max(15, Math.round(width / 55));
  if (tracks.length) {
    ctx.font = `650 ${font}px "Segoe UI", sans-serif`;
    ctx.textBaseline = "top";
    ctx.lineWidth = stroke;
  }
  for (const object of tracks) {
    const color = object.label === "Drone" ? "#83e3f2" : "#ffd18a";
    const [left, top, right, bottom] = object.box.map((v, i) => v * (i % 2 ? height : width));
    const pad = Math.max(4, Math.min(24, (right-left)/4, (bottom-top)/4));
    ctx.fillStyle = object.label === "Drone" ? "#83e3f218" : "#ffd18a18";
    ctx.fillRect(left, top, right-left, bottom-top);
    ctx.strokeStyle = color;
    ctx.beginPath();
    ctx.moveTo(left, top+pad); ctx.lineTo(left, top); ctx.lineTo(left+pad, top);
    ctx.moveTo(right-pad, top); ctx.lineTo(right, top); ctx.lineTo(right, top+pad);
    ctx.moveTo(left, bottom-pad); ctx.lineTo(left, bottom); ctx.lineTo(left+pad, bottom);
    ctx.moveTo(right-pad, bottom); ctx.lineTo(right, bottom); ctx.lineTo(right, bottom-pad);
    ctx.stroke();
    const label = object.label === "Drone" ? "Drone" :
      `${object.label} #${object.id}  ${Math.round(object.score * 100)}%`;
    const key = `${font}/${label}`;
    if (labelWidths.size > 200) labelWidths.clear();
    if (!labelWidths.has(key)) labelWidths.set(key, ctx.measureText(label).width + 15);
    const labelWidth = labelWidths.get(key);
    const labelHeight = font + 9;
    const x = Math.max(0, Math.min(left, width - labelWidth));
    const y = top > labelHeight ? top - labelHeight : Math.min(bottom + 2, height - labelHeight);
    ctx.fillStyle = "#101c20ed";
    ctx.fillRect(x, y, labelWidth, labelHeight);
    ctx.fillStyle = color;
    ctx.fillRect(x, y, 3, labelHeight);
    ctx.fillStyle = color;
    ctx.fillText(label, x + 6, y + 3);
  }
  output.hidden = false;
  if (time > lastPainted) {
    lastPainted = time;
    output.dataset.overlayTime = time.toFixed(3);
  }
}

function receiveFlow({ data }) {
  if (data.generation !== revision) return;
  if (data.ack === awaitingFlow) awaitingFlow = null;
  if (data.ack === queuedAnchor) queuedAnchor = null;
  if (data.needsPixelBuffer) {
    transferFileFrames = false;
    return;
  }
  if (document.hidden || video.seeking || video.paused || !Number.isFinite(data.time)) return;
  // موقع مکث دیکودر، ساعت پخش ممکن است جلوتر از تصویر باشد.
  // کادر را با آخرین فریمی که واقعاً نمایش داده شد می‌سنجیم.
  const lag = (presentedTime ?? video.currentTime) - data.time;
  if (data.time < lastPainted) return;
  const projection = Math.min(.067, Math.max(0, lag));
  const currentTracks = Math.abs(lag) < .24 ? data.tracks.map(object => {
    if (!object.velocity || !projection) return object;
    const box = object.box.map((value,i) => {
      const axis = i % 2;
      const cap = (object.box[axis+2]-object.box[axis]) * .55;
      const offset = Math.max(-cap, Math.min(cap, object.velocity[axis] * projection));
      return Math.max(0, Math.min(1, value+offset));
    });
    return { ...object, box };
  }) : [];
  const aircraft = currentTracks.find(object => object.label === "Drone");
  if (aircraft) lastAircraft = { box: aircraft.box, time: data.time };
  draw(currentTracks, data.time);
  if (currentTracks.length) output.dataset.positionAge = String(Math.round(Math.abs(lag) * 1000));
  else delete output.dataset.positionAge;
}
function handleFlowError() {
  flow?.terminate();
  flow = null;
  detectionError("The tracking worker could not load.");
}
function detectionError(reason) {
  if (cameraStream) {
    closeCamera();
  } else {
    fileDetectionFailed = true;
    releaseReader();
    cancelLoop();
    resetPreview();
  }
  message(reason);
}
function flowWorker() {
  if (!flow) {
    flow = new Worker("/live-flow.js");
    flow.onmessage = receiveFlow;
    flow.onerror = handleFlowError;
    flow.postMessage({type:"reset", generation:revision});
  }
  return flow;
}

async function analyze(id, sampledAt, sampleTime, signal) {
  const stamp = revision;
  const lead = (readerTime ?? -1) - sampleTime;
  const buffered = fileReader && fileReader.readyState >= 2 && !fileReader.seeking &&
    !fileReader.ended && lead >= .22*video.playbackRate && lead <= 1.3*video.playbackRate;
  const input = buffered ? fileReader : video;
  if (buffered) sampleTime = bufferedSampleTime = readerTime;
  if (fileReader && performance.now()-readerOpenedAt > 750) {
    decoderLeadMisses = buffered ? 0 : decoderLeadMisses+1;
    if (decoderLeadMisses >= 3) limitFileDecoder();
  }
  const scale = Math.min(1, 1024 / Math.max(video.videoWidth, video.videoHeight));
  const width = Math.max(1, Math.round(video.videoWidth * scale));
  const height = Math.max(1, Math.round(video.videoHeight * scale));
  if (capture.width !== width) capture.width = width;
  if (capture.height !== height) capture.height = height;
  captureContext.drawImage(input, 0, 0, capture.width, capture.height);
  const frame = await new Promise(resolve => capture.toBlob(resolve, "image/jpeg", .84));
  if (!frame) throw new Error("This browser could not capture the video frame.");
  if (revision !== stamp || video.paused || video.seeking) return;
  if (!token) {
    await connectDetector();
    if (revision !== stamp || video.paused || video.seeking) return;
  }
  const headers = { "Content-Type": "image/jpeg", "X-Review-Token": token, "X-Objects": "both" };
  // Keep the street-vehicle detector on every frame. Its larger companion
  // runs on alternate samples when both classes compete for CPU time.
  // The more expensive aerial car view can stop an entire short live pass
  // from reaching the player. Begin with the faster full-frame models.
  if (quickPass) headers["X-Sampling-Pass"] = "quick";
  if (lastAircraft && Math.abs(sampleTime-lastAircraft.time) < .68) {
    const [left,top,right,bottom] = lastAircraft.box;
    const size = Math.max(right-left,bottom-top);
    if (size >= .008 && size <= .42) {
      headers["X-Drone-Region"] = [(left+right)*.5,(top+bottom)*.5,size].map(value => value.toFixed(4)).join(",");
    }
  }
  let response;
  try {
    response = await fetch("/api/live", { method: "POST", headers, body: frame, signal });
  } catch (cause) {
    if (revision !== stamp) return;
    if (++connectionFailures >= 4) throw new Error("Cannot reach the local detector. Reopen Video Review Studio.");
    return;
  }
  if (revision !== stamp) return;
  connectionFailures = 0;
  if (response.status === 429) return;
  if (response.status === 403) {
    token = undefined;
    return;
  }
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "Live detection failed.");
  if (revision !== stamp || video.paused || video.seeking || document.hidden) return;
  if (fileUrl) {
    fileTurnaround = .72*fileTurnaround+.28*(performance.now()-sampledAt)/1000;
    if (buffered && fileReader) {
      // When recognition keeps taking most of the lead, release the second
      // decoder to leave more CPU time for the shared engine and the player.
      slowBufferedChecks = fileTurnaround > .72 ? slowBufferedChecks+1 : 0;
      if (slowBufferedChecks >= 3) limitFileDecoder();
    }
  }
  const wasQuick = headers["X-Sampling-Pass"] === "quick";
  if (!wasQuick) lastDetailedSample = sampleTime;
  const prominentRoadCar = wasQuick && !cameraStream && result.objects.some(object =>
    object.class === "Car" && object.strong && object.confidence >= .58 &&
    (object.box[2]-object.box[0])*(object.box[3]-object.box[1]) >= width*height*.025);
  const confirmedDrone = result.objects.some(object => object.class === "Drone" && object.strong);
  // Keep the aerial vehicle check periodic even on a GPU. A confirmed object
  // lets us use the shorter scan between detailed passes.
  quickPass = !wasQuick || ((confirmedDrone || prominentRoadCar) && sampleTime-lastDetailedSample < .85);
  const objects = result.objects.map(object => ({
    ...object, box: object.box.map((v, i) => v / (i % 2 ? height : width))
  }));
  const packet = { sampleTime, objects };
  if (buffered) {
    readyResults.push(packet);
    releaseResults();
  } else dispatchResult(packet,id);
}

function dispatchResult(packet, id) {
  if (packet.sampleTime <= lastDetectionTime) return;
  lastDetectionTime = packet.sampleTime;
  flow.postMessage({ type: "detect", generation: revision, id, objects: packet.objects });
}

function releaseResults() {
  const last = frameAnchors.at(-1);
  if (!last) return;
  while (readyResults.length && readyResults[0].sampleTime <= last.time+fileFrameTolerance) {
    const packet = readyResults.shift();
    const anchor = frameAnchors.find(item=>Math.abs(item.time-packet.sampleTime)<=fileFrameTolerance);
    if (anchor) {
      decoderAnchorMisses = 0;
      dispatchResult(packet,anchor.id);
    } else if (fileReader && ++decoderAnchorMisses >= 3) {
      limitFileDecoder();
    }
  }
}

// A busy decoder needs CPU time between analysis jobs, especially for 4K uploads.
function measureDisplayLoad(now, mediaTime) {
  if (!fileUrl || (lastQualitySample && now-lastQualitySample.now < 1200)) return;
  const quality = video.getVideoPlaybackQuality?.();
  const current = {now, mediaTime, total:quality?.totalVideoFrames || 0, dropped:quality?.droppedVideoFrames || 0};
  const prior = lastQualitySample;
  lastQualitySample = current;
  if (!prior) return;
  const frames = current.total-prior.total;
  const missed = frames > 0 ? (current.dropped-prior.dropped)/frames : 0;
  const pace = (mediaTime-prior.mediaTime)*1000 / ((now-prior.now)*video.playbackRate);
  if (missed > .10 || pace < .85) displayLoad = 2;
  else if (missed > .04 || pace < .93) displayLoad = Math.max(1,displayLoad);
  else displayLoad = Math.max(0,displayLoad-1);
  decoderPressure = displayLoad ? decoderPressure+1 : 0;
  if (fileReader && (displayLoad === 2 || decoderPressure >= 2)) limitFileDecoder();
}

function limitFileDecoder() {
  decoderLimited = true;
  releaseReader();
}

function sendDisplayFrame(id, time, width, height) {
  const worker = flowWorker();
  const packet = {type:"frame", generation:revision, id, time, width, height};
  if (fileUrl && transferFileFrames) {
    let surface;
    try {
      surface = new VideoFrame(video);
      worker.postMessage({...packet, surface}, [surface]);
      return;
    } catch {
      surface?.close();
      transferFileFrames = false;
    }
  }
  if (flowCanvas.width !== width) flowCanvas.width = width;
  if (flowCanvas.height !== height) flowCanvas.height = height;
  flowContext.drawImage(video, 0, 0, width, height);
  const pixels = flowContext.getImageData(0, 0, width, height).data.buffer;
  worker.postMessage({...packet, pixels}, [pixels]);
}

function loop() {
  if (fileDetectionFailed || callback != null || video.paused || video.ended || video.seeking || document.hidden) return;
  const tick = (now, frame) => {
    callback = null;
    if (video.paused || video.ended || video.seeking || document.hidden) return;
    const seconds = frame?.mediaTime ?? video.currentTime;
    presentedTime = seconds;
    if (recordedFile) {
      recordedFile.present(seconds);
      loop();
      return;
    }
    if (!output.hidden && seconds - lastPainted > .24) hideStaleOverlay();
    measureDisplayLoad(now, seconds);
    const sampleDue = !pending && now >= nextFileSampleAt && now - lastSubmitted >= 85;
    const needsAnchor = (bufferedSampleTime !== null && Math.abs(bufferedSampleTime-seconds)<=fileFrameTolerance) ||
      readyResults.some(packet=>Math.abs(packet.sampleTime-seconds)<=fileFrameTolerance);
    // Keep at most one extra frame for the detector while the worker is
    // painting traffic. Inference and rendering can then make progress together.
    const flowInterval = displayLoad === 2 ? 80 : displayLoad === 1 ? 50 : 26;
    if (video.readyState < 2 || (!needsAnchor && now-lastFlow < flowInterval) ||
        (awaitingFlow != null && ((!sampleDue && !needsAnchor) || queuedAnchor != null))) {
      loop();
      return;
    }
    const scale = Math.min(1, 416 / Math.max(video.videoWidth, video.videoHeight));
    const width = Math.max(8, Math.floor(video.videoWidth * scale / 4) * 4);
    const height = Math.max(8, Math.floor(video.videoHeight * scale / 4) * 4);
    const id = ++flowFrameId;
    lastFlow = now;
    if (awaitingFlow != null) queuedAnchor = id;
    awaitingFlow = id;
    sendDisplayFrame(id, seconds, width, height);
    frameAnchors.push({ id, time: seconds });
    while (frameAnchors.length > 1 && frameAnchors[0].time < seconds-2.65) frameAnchors.shift();
    releaseResults();
    if (sampleDue) {
      lastSubmitted = now;
      const stamp = revision;
      analysisAbort = new AbortController();
      const task = analyze(id, performance.now(), seconds, analysisAbort.signal).catch(cause => {
        if (stamp !== revision) return;
        detectionError(cause.message);
      }).finally(() => {
        if (pending !== task) return;
        pending = null;
        analysisAbort = null;
        bufferedSampleTime = null;
        if (stamp === revision && fileUrl && displayLoad) nextFileSampleAt = performance.now() + 160*displayLoad;
      });
      pending = task;
    }
    loop();
  };
  callback = nativeFrames ? video.requestVideoFrameCallback(tick) : requestAnimationFrame(tick);
}

function clearSource() {
  fileDetectionFailed = false;
  autoplaySource = null;
  preparingPlayback = null;
  releaseReader();
  video.pause();
  cancelLoop();
  resetPreview();
  if (fileUrl?.startsWith("blob:")) URL.revokeObjectURL(fileUrl);
  fileUrl = undefined;
  video.srcObject = null;
  video.removeAttribute("src");
  video.load();
  video.hidden = true;
  $("live-no-source").hidden = false;
  fullscreen.disabled = true;
}

function closeCamera() {
  if (!cameraButton) return;
  cameraRequest++;
  openingCamera = false;
  const stream = cameraStream;
  cameraStream = undefined;
  if (stream) {
    stream.getTracks().forEach(track => track.stop());
    clearSource();
  }
  cameraButton.textContent = "Start webcam";
  cameraButton.setAttribute("aria-pressed", "false");
  $("input-title").textContent = "Camera preview";
  video.setAttribute("aria-label", "Camera preview");
  video.controls = true;
  video.muted = false;
}

cameraButton?.addEventListener("click", async () => {
  if (cameraStream || openingCamera) {
    closeCamera();
    return;
  }
  message();
  if (!navigator.mediaDevices?.getUserMedia) {
    message("Webcam access is unavailable in this browser. Open the local page in Chrome or Edge.");
    return;
  }
  const request = ++cameraRequest;
  openingCamera = true;
  cameraButton.textContent = "Cancel webcam";
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } },
      audio: false,
    });
    if (request !== cameraRequest) {
      stream.getTracks().forEach(track => track.stop());
      return;
    }
    clearSource();
    openingCamera = false;
    cameraStream = stream;
    for (const track of stream.getVideoTracks()) {
      track.addEventListener("ended", () => {
        if (cameraStream !== stream) return;
        closeCamera();
        message("Reconnect the webcam, then select Start webcam.");
      });
    }
    cameraButton.textContent = "Stop webcam";
    cameraButton.setAttribute("aria-pressed", "true");
    $("input-title").textContent = "Webcam preview";
    video.setAttribute("aria-label", "Webcam preview");
    video.controls = false;
    video.muted = true;
    video.hidden = false;
    fullscreen.disabled = false;
    $("live-no-source").hidden = true;
    video.srcObject = stream;
    await video.play();
  } catch (cause) {
    if (request !== cameraRequest) return;
    closeCamera();
    const hints = {
      NotAllowedError: "Allow camera access for this site and check the Windows camera privacy settings.",
      NotFoundError: "Connect a webcam, then select Start webcam.",
      NotReadableError: "The webcam could not be opened. Check the camera shutter and close other apps using it.",
    };
    message(hints[cause.name] || cause.message || "The webcam could not be opened.");
  }
});

if (cameraButton) cameraButton.disabled = false;

function openVideo(source, title, poster = "", autoplay = true) {
  closeCamera();
  clearSource();
  message();
  fileUrl = typeof source === "string" ? source : URL.createObjectURL(source);
  autoplaySource = autoplay ? fileUrl : null;
  video.poster = poster;
  video.src = fileUrl;
  $("input-title").textContent = title || "Source playback";
  video.hidden = false;
  $("live-no-source").hidden = true;
}

for (const clip of assignmentClips) {
  clip.addEventListener("click", () => {
    if (clip.getAttribute("aria-pressed") !== "true") {
      for (const other of assignmentClips) {
        other.setAttribute("aria-pressed", String(other === clip));
        const icon=other.querySelector(".clip-play");
        if (icon) icon.textContent=other === clip ? "●" : "▶";
      }
      openVideo(clip.dataset.source, clip.dataset.clip, clip.dataset.poster);
    }
    if (video.paused && !autoplaySource) startPlayback();
  });
}

$("live-file")?.addEventListener("change", event => {
  const file = event.target.files[0];
  if (!file) return;
  openVideo(file, file.name);
});
function sourceReady() {
  if (cameraStream || !fileUrl) return;
  fullscreen.disabled = false;
  $("live-position").textContent = timestamp(0);
  if (autoplaySource === fileUrl) {
    autoplaySource = null;
    startPlayback();
  }
}
video.addEventListener("loadedmetadata", sourceReady);
if (video.readyState >= 1) sourceReady();
video.addEventListener("error", () => {
  if (!fileUrl) return;
  message(fileUrl.startsWith("blob:") ? "Choose a video your browser can play, such as H.264 MP4 or WebM." :
    "The local video file could not be loaded. Reopen Video Review Studio and try again.");
});
video.addEventListener("play", () => {
  if (video.paused) return;
  if (fileUrl && !cameraStream) {
    const preparedRecording = recordedFile?.consumePreparation();
    if (recordedFile && !preparedRecording && !preparingPlayback && !document.hidden) {
      // The native Play button and the clip card share the same bounded startup.
      primingNativePlay = true;
      video.pause();
      startPlayback();
      return;
    }
    // Start fresh here. An old reply can still come back after replay.
    resetPreview(preparedRecording);
    fileDetectionFailed = false;
    $("live-position").textContent = timestamp(video.currentTime);
    if (!recordedFile && !preparingPlayback) bufferFile();
  }
  message();
  loop();
});
video.addEventListener("pause", () => {
  if (primingNativePlay) {
    primingNativePlay = false;
    return;
  }
  if (!video.paused) return;
  recordedFile?.reset();
  releaseReader();
  if (!fileUrl && !cameraStream) return;
  cancelLoop();
  if (video.ended && recordedFile) output.hidden = true;
  else if (video.ended) hideStaleOverlay();
});
video.addEventListener("playing", () => recordedFile?.start());
video.addEventListener("seeking", () => {
  releaseReader();
  resetPreview();
});
video.addEventListener("ratechange", () => { if (fileReader) fileReader.playbackRate = video.playbackRate; });
video.addEventListener("waiting", () => {
  if (fileReader && lastQualitySample && !video.paused && !video.seeking && !video.ended) limitFileDecoder();
});
video.addEventListener("seeked", () => {
  $("live-position").textContent = timestamp(video.currentTime);
  if (recordedFile && video.paused && !preparingPlayback && !autoplaySource)
    recordedFile.inspectStillFrame();
  else recordedFile?.start();
  if (!recordedFile && !preparingPlayback && !video.paused) bufferFile();
  loop();
});
video.addEventListener("timeupdate", () => {
  if (fileUrl || cameraStream) $("live-position").textContent = timestamp(video.currentTime);
});
document.addEventListener("visibilitychange", () => {
  if (document.hidden) {
    releaseReader();
    cancelLoop();
    resetPreview();
  }
  else {
    if (!recordedFile && !video.paused && !video.seeking) bufferFile();
    loop();
  }
});
fullscreen.addEventListener("click", async () => {
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await stage.requestFullscreen();
  } catch {
    message("Fullscreen is unavailable in this browser.");
  }
});
async function startPlayback() {
  if (preparingPlayback || !fileUrl) return;
  const attempt = Symbol();
  const fileDeadline = performance.now() + fileBufferStartup;
  preparingPlayback = attempt;
  message();
  try {
    if (!detectorReady) connectDetector(true).catch(() => {});
    if (video.paused) {
      if (video.ended) {
        video.currentTime = 0;
        const seekDeadline = recordedFile ? performance.now()+1000 : Math.min(fileDeadline,performance.now()+500);
        while (video.seeking && preparingPlayback === attempt && performance.now()<seekDeadline)
          await new Promise(resolve => setTimeout(resolve,16));
      }
      if (preparingPlayback !== attempt) return;
      if (recordedFile) {
        resetPreview();
        await recordedFile.prepare();
      } else {
        decoderLimited = false;
        await bufferFile(attempt,fileDeadline);
      }
    }
    if (preparingPlayback !== attempt) return;
    await video.play();
  } catch (cause) {
    if (preparingPlayback !== attempt) return;
    message(cause.message);
  } finally {
    if (preparingPlayback === attempt) preparingPlayback = null;
  }
}
window.addEventListener("pagehide", event => {
  recordedFile?.reset();
  releaseReader();
  analysisAbort?.abort();
  if (cameraStream || openingCamera) closeCamera();
  flow?.terminate();
  flow = null;
  if (fileUrl?.startsWith("blob:") && !event.persisted) URL.revokeObjectURL(fileUrl);
});
