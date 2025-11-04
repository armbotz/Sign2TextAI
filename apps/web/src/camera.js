// camera.js

// Open the camera (video only). Mic is handled by the STT pipeline.
export async function openCamera(videoEl, opts = {}) {
  if (!videoEl) throw new Error('Video element is required');
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error('Camera API is not supported in this browser');
  }

  const constraints = {
    video: {
      facingMode: 'user',
      width:  { ideal: 640 },
      height: { ideal: 480 },
      ...opts.video
    },
    audio: false,
  };

  const stream = await navigator.mediaDevices.getUserMedia(constraints);
  videoEl.srcObject = stream;
  await videoEl.play().catch(() => {});
  return stream;
}

// Stop the given MediaStream and detach from the <video>.
export function stopStream(stream, videoEl) {
  try {
    if (stream) stream.getTracks().forEach(t => t.stop());
  } catch {}
  try {
    if (videoEl && videoEl.srcObject) videoEl.srcObject = null;
  } catch {}
}