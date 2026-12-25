/**
 * Audio from the browser for the live page: a microphone / line in / loopback
 * device, or the sound of a shared tab. Delivers mono float32 blocks of ~0.1 s.
 * ("Computer audio" does not go through the browser, see live_engine.py.)
 */

/** Collects ~0.1 s of mono samples and posts them to the page. */
const WORKLET = `
class Grab extends AudioWorkletProcessor {
  constructor() { super(); this.buf = new Float32Array(Math.round(sampleRate / 10)); this.n = 0; }
  process(inputs) {
    const chans = inputs[0];
    if (!chans.length) return true;
    for (let i = 0; i < chans[0].length; i++) {
      let v = 0;
      for (const c of chans) v += c[i] / chans.length;
      this.buf[this.n++] = v;
      if (this.n === this.buf.length) { this.port.postMessage(this.buf.slice()); this.n = 0; }
    }
    return true;
  }
}
registerProcessor('grab', Grab);`;

export interface Capture { rate: number; stop(): void }

/** Opens the source ('tab' or an input device id, '' = default input) and calls `onBlock` for every block. */
export async function capture(source: string, onBlock: (x: Float32Array) => void, onEnd: () => void): Promise<Capture> {
  let stream: MediaStream;
  if (source === 'tab') {
    stream = await navigator.mediaDevices.getDisplayMedia({ video: true, audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
    if (!stream.getAudioTracks().length) {
      stream.getTracks().forEach((t) => t.stop());
      throw new Error('No sound was shared. Pick a tab and switch on “Also share tab audio”.');
    }
  } else {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { deviceId: source ? { exact: source } : undefined, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
    });
  }
  const ctx = new AudioContext();
  const url = URL.createObjectURL(new Blob([WORKLET], { type: 'text/javascript' }));
  await ctx.audioWorklet.addModule(url);
  URL.revokeObjectURL(url);
  const node = new AudioWorkletNode(ctx, 'grab', { numberOfOutputs: 1 });
  node.port.onmessage = (e: MessageEvent<Float32Array>) => onBlock(e.data);
  ctx.createMediaStreamSource(new MediaStream(stream.getAudioTracks())).connect(node);
  node.connect(ctx.destination); // silent output; keeps the graph running
  stream.getAudioTracks()[0].addEventListener('ended', onEnd);
  return { rate: ctx.sampleRate, stop: () => { stream.getTracks().forEach((t) => t.stop()); void ctx.close(); } };
}
