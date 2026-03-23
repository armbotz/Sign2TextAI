import { RTCPeerConnection, RTCSessionDescription, mediaDevices, MediaStream } from 'react-native-webrtc';
import Constants from 'expo-constants';

import { Platform } from 'react-native';

// Backend URL resolution
// Tries to auto-resolve the backend IP. The Android Emulator uses 10.0.2.2 to route to the host PC's localhost.
const getBackendHost = () => {
  if (Platform.OS === 'android') {
      return Constants.isDevice ? '192.168.1.20' : '10.0.2.2';
  }
  return Constants.expoConfig?.hostUri?.split(':')[0] || '127.0.0.1';
};

export const BACKEND_URL = __DEV__ 
  ? `http://${getBackendHost()}:8000` 
  : 'https://your-production-url.com';

let peerConnection: RTCPeerConnection | null = null;
let localStream: MediaStream | null = null;

export const initWebRTC = async (isFront = true): Promise<MediaStream> => {
  // 1. Get local camera stream
  const devices = await mediaDevices.enumerateDevices();
  const videoSourceId = devices.find(
    (device: any) => device.kind === 'videoinput' && device.facing === (isFront ? 'front' : 'environment')
  );

  const stream = await mediaDevices.getUserMedia({
    audio: false,
    video: {
      mandatory: {
        minWidth: 480,
        minHeight: 640,
        minFrameRate: 15,
      },
      facingMode: isFront ? 'user' : 'environment',
      optional: videoSourceId ? [{ sourceId: videoSourceId }] : [],
    },
  });

  localStream = stream as MediaStream;

  // 2. Create Peer Connection
  // We use Google's public STUN servers to resolve our ICE candidates
  const configuration = { iceServers: [{ urls: 'stun:stun.l.google.com:19302' }] };
  peerConnection = new RTCPeerConnection(configuration);

  // 3. Add media tracks to the connection
  stream.getTracks().forEach((track: any) => {
    peerConnection?.addTrack(track, stream);
  });

  // 4. Create and set Local Offer
  const offer = await peerConnection.createOffer({});
  await peerConnection.setLocalDescription(offer);

  // 5. Signal the Backend to get the Answer
  try {
    const response = await fetch(`${BACKEND_URL}/offer`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        sdp: offer.sdp,
        type: offer.type,
      }),
    });
    
    if (response.ok) {
        const answer = await response.json();
        await peerConnection.setRemoteDescription(new RTCSessionDescription(answer));
        console.log("✅ WebRTC Connected to FastApi Backend!");
    } else {
        const err = await response.text();
        console.error("❌ Backend WebRTC offer failed:", err);
    }
  } catch (e) {
    console.error("❌ Failed to reach FastApi /offer endpoint:", e);
  }

  return localStream;
};

export const cleanupWebRTC = () => {
  if (localStream) {
    localStream.getTracks().forEach((t: any) => t.stop());
    localStream.release();
  }
  if (peerConnection) {
    peerConnection.close();
  }
  localStream = null;
  peerConnection = null;
};

export const toggleCameraFacing = () => {
  if (localStream) {
    localStream.getVideoTracks().forEach((track: any) => {
      if (typeof track._switchCamera === 'function') {
        track._switchCamera();
      }
    });
  }
};
