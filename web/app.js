const MIN_WORDS = 30;
const SOLID_WORDS = 100;
const UNSURE_AT = 0.35;
const SUSPICIOUS_AT = 0.5;
const SCAM_AT = 0.8;
const HEARD_LEVEL = 0.002;
const DEAD_SECONDS = 5;
const ARC = 405.3;
const BARS = 56;
const ACTIONS = { idle: "Start listening", recording: "Pause", paused: "Resume", ended: "New call" };

const el = (id) => document.getElementById(id);
let audio = null;
const call = { mode: "idle", elapsed: 0 };
let parts = [];
let samples = 0;
let quiet = 0;
let heard = false;
let peak = 0;
let silent = 0;
let queue = Promise.resolve();
let pending = 0;
let session = 0;
let latest = 0;
let typing = null;
let history = [];
let levels = new Array(BARS).fill(0);
let frameLevel = 0;

function setStatus(message) { el("status").textContent = message; }

function idleStatus() {
  if (audio && audio.dead) return setStatus("No speech heard yet. Start talking. If the bars stay flat, press the mic mute key, check Windows sound settings or pick another microphone.");
  const busy = pending > 0;
  if (call.mode === "recording") return setStatus(busy ? "Listening and transcribing" : "Listening");
  if (call.mode === "paused") return setStatus(busy ? "Paused. Finishing the transcript" : "Paused. Resume to continue this call, or end it.");
  if (call.mode === "ended") return setStatus(busy ? "Finishing the transcript" : "Call ended. Press the microphone to record a new call.");
  setStatus("Press Start and speak.");
}

function setMode(mode) {
  call.mode = mode;
  el("controls").dataset.mode = mode;
  el("action").textContent = ACTIONS[mode];
  el("record").setAttribute("aria-label", ACTIONS[mode]);
  el("end").disabled = mode !== "recording" && mode !== "paused";
}

function showTime(milliseconds) {
  const seconds = Math.floor(milliseconds / 1000);
  el("timer").textContent = `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
}

function microphoneProblem(error) {
  if (error.name === "NotAllowedError") return "The microphone is blocked. Click the lock icon beside the address, allow the microphone, then reload.";
  if (error.name === "NotFoundError" || error.name === "OverconstrainedError") return "That microphone was not found. Pick another one below.";
  if (error.name === "NotReadableError") return "Windows could not open the microphone. Close other apps that use it, such as Zoom.";
  return "Microphone unavailable: " + error.message;
}

function drawWave() {
  const canvas = el("wave");
  const scale = window.devicePixelRatio || 1;
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (canvas.width !== Math.round(width * scale)) { canvas.width = Math.round(width * scale); canvas.height = Math.round(height * scale); }
  const pen = canvas.getContext("2d");
  pen.setTransform(scale, 0, 0, scale, 0, 0);
  pen.clearRect(0, 0, width, height);
  const step = width / BARS;
  pen.fillStyle = audio ? "#5eead4" : "#33446b";
  levels.forEach((level, i) => {
    const tall = Math.max(3, Math.min(1, Math.sqrt(level) * 2.6) * height);
    pen.fillRect(i * step + step * 0.25, (height - tall) / 2, step * 0.5, tall);
  });
}

function tick(started, last) {
  return (now) => {
    if (!audio || audio.started !== started) return;
    if (now - last >= 60) {
      levels = [...levels.slice(1), frameLevel];
      el("wave").dataset.level = frameLevel.toFixed(4);
      frameLevel = 0;
      showTime(call.elapsed + Date.now() - started);
      drawWave();
      last = now;
    }
    requestAnimationFrame(tick(started, last));
  };
}

async function listDevices(current) {
  const inputs = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "audioinput" && d.deviceId && d.label);
  if (!inputs.length) return;
  const picker = el("device");
  const chosen = picker.value || current;
  picker.replaceChildren(new Option("System default", ""), ...inputs.filter((d) => d.deviceId !== "default").map((d) => new Option(d.label, d.deviceId)));
  picker.value = [...picker.options].some((o) => o.value === chosen) ? chosen : "";
}

async function request(url, options) {
  const response = await fetch(url, options);
  const body = await response.json();
  if (!response.ok) throw new Error(body.error || "Request failed");
  return body;
}

function resetCapture() {
  parts = []; samples = 0; quiet = 0; heard = false; peak = 0;
}

function flush() {
  if (!audio) return;
  const rate = audio.context.sampleRate;
  const take = heard;
  const joined = new Float32Array(samples);
  let offset = 0;
  for (const part of parts) { joined.set(part, offset); offset += part.length; }
  resetCapture();
  if (!take) return;
  const owner = session;
  pending += 1;
  idleStatus();
  queue = queue.then(async () => {
    try {
      const body = await request(`/api/audio?rate=${rate}`, { method: "POST", body: joined.buffer });
      pending -= 1;
      if (owner === session && body.text) {
        const box = el("transcript");
        box.value = (box.value.trim() + " " + body.text).trim();
        box.scrollTop = box.scrollHeight;
        await analyze();
      }
      idleStatus();
    } catch (error) {
      pending -= 1;
      setStatus("Transcription failed: " + error.message);
    }
  });
}

function receive(block) {
  if (!audio) return;
  parts.push(block);
  samples += block.length;
  let sum = 0;
  for (const value of block) sum += value * value;
  const level = Math.sqrt(sum / block.length);
  frameLevel = Math.max(frameLevel, level);
  peak = Math.max(peak, level);
  if (level >= HEARD_LEVEL) { heard = true; audio.alive = true; }
  const pause = Math.min(0.02, Math.max(HEARD_LEVEL, peak * 0.15));
  quiet = level < pause ? quiet + block.length : 0;
  const rate = audio.context.sampleRate;
  if (!audio.alive) silent += block.length;
  const dead = !audio.alive && silent >= rate * DEAD_SECONDS;
  if (dead !== audio.dead) { audio.dead = dead; idleStatus(); }
  const ready = (samples >= rate * 4 && quiet >= rate * 0.6) || samples >= rate * 10;
  if ((ready && pending === 0) || samples >= rate * 25) flush();
}

async function openMic() {
  const button = el("record");
  const owner = session;
  button.disabled = true;
  el("end").disabled = true;
  setStatus("Asking for the microphone");
  let stream = null;
  let context = null;
  try {
    const device = el("device").value;
    stream = await navigator.mediaDevices.getUserMedia({ audio: device ? { deviceId: { exact: device } } : true });
    context = new AudioContext();
    await context.audioWorklet.addModule("/tap.js");
    const node = new AudioWorkletNode(context, "tap");
    const mute = context.createGain();
    mute.gain.value = 0;
    context.createMediaStreamSource(stream).connect(node).connect(mute).connect(context.destination);
    await context.resume();
    if (owner !== session) {
      stream.getTracks().forEach((track) => track.stop());
      context.close();
      idleStatus();
    } else {
      if (call.mode !== "paused") { call.elapsed = 0; replaceTranscript(""); }
      resetCapture();
      silent = 0;
      audio = { context, stream, dead: false, alive: false, started: Date.now() };
      node.port.onmessage = (event) => receive(event.data);
      stream.getAudioTracks()[0].onended = () => {
        pause();
        setStatus("The microphone disconnected. Pick one below and press Resume.");
      };
      setMode("recording");
      requestAnimationFrame(tick(audio.started, 0));
      idleStatus();
      listDevices(device).catch(() => {});
    }
  } catch (error) {
    if (stream) stream.getTracks().forEach((track) => track.stop());
    if (context) context.close();
    setStatus(microphoneProblem(error));
    setMode(call.mode);
  }
  button.disabled = false;
}

function closeMic() {
  if (!audio) return;
  flush();
  call.elapsed += Date.now() - audio.started;
  audio.stream.getTracks().forEach((track) => { track.onended = null; track.stop(); });
  audio.context.close();
  audio = null;
  levels = new Array(BARS).fill(0);
  drawWave();
  showTime(call.elapsed);
}

function pause() {
  closeMic();
  setMode("paused");
  idleStatus();
}

function endCall() {
  closeMic();
  setMode("ended");
  idleStatus();
}

function resetCall(text) {
  closeMic();
  setMode("idle");
  call.elapsed = 0;
  showTime(0);
  replaceTranscript(text);
  idleStatus();
}

function chips(id, words) {
  const box = el(id);
  const key = words.join("|");
  if (box.dataset.key === key) return;
  box.dataset.key = key;
  box.replaceChildren(...(words.length ? words : [""]).map((word, i) => {
    const chip = document.createElement(word ? "span" : "em");
    chip.textContent = word || "Nothing yet";
    chip.style.animationDelay = i * 35 + "ms";
    return chip;
  }));
}

function drawTrend() {
  const points = history.length === 1 ? [history[0], history[0]] : history;
  const line = points.map((value, i) => `${(i / (points.length - 1)) * 300},${57 - value * 54}`).join(" ");
  el("trend").setAttribute("points", line);
  el("area").setAttribute("points", line ? `0,60 ${line} 300,60` : "");
}

function show(state, verdict, score, hint, data) {
  const heading = el("verdict");
  if (heading.textContent !== verdict) {
    heading.classList.remove("pop");
    void heading.offsetWidth;
    heading.classList.add("pop");
  }
  document.body.dataset.state = state;
  heading.textContent = verdict;
  el("score").textContent = score;
  el("hint").textContent = hint;
  const percent = data ? Math.round(data.scam_probability * 100) : 0;
  el("gaugeValue").textContent = data ? percent + "%" : "--";
  el("arc").style.strokeDasharray = `${(ARC * percent) / 100} 540.4`;
  el("arc").style.opacity = data ? "1" : "0";
  for (const label of ["legit", "human_scam", "ai_scam"]) {
    const share = data ? data.probs[label] : 0;
    el("bar_" + label).style.transform = `scaleX(${share})`;
    el("num_" + label).textContent = Math.round(share * 100) + "%";
  }
  chips("towardScam", data ? data.toward_scam : []);
  chips("towardLegit", data ? data.toward_legit : []);
  drawTrend();
}

function judge(scam, early) {
  if (scam >= SCAM_AT) return ["scam", "Likely scam"];
  if (scam >= SUSPICIOUS_AT) return ["warn", "Suspicious"];
  if (scam >= UNSURE_AT) return ["unsure", "Unsure"];
  return early ? ["early", "No scam signs yet"] : ["legit", "Looks legit"];
}

async function analyze() {
  const ticket = ++latest;
  const text = el("transcript").value.trim();
  const words = text ? text.split(/\s+/).length : 0;
  el("count").textContent = words + (words === 1 ? " word" : " words");
  el("reliability").style.transform = `scaleX(${Math.min(1, words / SOLID_WORDS)})`;
  if (words < MIN_WORDS) history = [];
  if (!words) return show("idle", "Waiting", "No speech yet", `The verdict appears after ${MIN_WORDS} words.`, null);
  if (words < MIN_WORDS) return show("collect", "Keep talking", `${words} of ${MIN_WORDS} words needed`, "Short snippets are too unreliable to judge.", null);
  try {
    const data = await request("/api/analyze", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text }) });
    if (ticket !== latest) return;
    if (data.empty) return show("collect", "Keep talking", "Nothing to judge yet", "", null);
    const scam = data.scam_probability;
    const early = words < SOLID_WORDS;
    const [state, verdict] = judge(scam, early);
    const notes = [];
    if (scam >= SCAM_AT) notes.push("Do not share codes, card numbers or passwords.");
    else if (scam >= UNSURE_AT) notes.push("Check who is calling before you share anything.");
    if (scam >= SUSPICIOUS_AT) notes.push(data.probs.ai_scam >= data.probs.human_scam ? "Reads most like an AI written scam script." : "Reads most like a human run scam.");
    if (early) notes.push(`Early guess until ${SOLID_WORDS} words.`);
    const peak = Math.round(scam * 100);
    const now = Math.round(data.latest_probability * 100);
    const summary = peak - now >= 10 ? `Highest in this call ${peak}%. Latest part ${now}%.` : `Scam probability ${peak}%`;
    history = [...history.slice(-39), data.latest_probability];
    show(state, verdict, summary, notes.join(" "), data);
  } catch (error) {
    if (ticket === latest) setStatus("Analysis failed: " + error.message);
  }
}

function replaceTranscript(text) {
  session += 1;
  resetCapture();
  history = [];
  el("transcript").value = text;
  analyze();
}

el("record").addEventListener("click", () => (audio ? pause() : openMic()));
el("end").addEventListener("click", endCall);
el("device").addEventListener("change", async () => { if (audio) { pause(); await openMic(); } });
el("transcript").addEventListener("input", () => {
  if (call.mode === "idle") history = [];
  clearTimeout(typing);
  typing = setTimeout(analyze, 500);
});
el("clear").addEventListener("click", () => resetCall(""));
document.querySelectorAll("[data-sample]").forEach((button) => button.addEventListener("click", async () => {
  try {
    const response = await fetch("/samples/" + button.dataset.sample);
    if (!response.ok) throw new Error("Sample not found");
    resetCall((await response.text()).trim());
  } catch (error) {
    setStatus("Could not load the sample: " + error.message);
  }
}));
window.addEventListener("resize", drawWave);
listDevices("").catch(() => {});
chips("towardScam", []);
chips("towardLegit", []);
drawWave();
