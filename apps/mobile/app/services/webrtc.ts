import { RTCPeerConnection, RTCSessionDescription, mediaDevices, MediaStream } from 'react-native-webrtc';
import Constants from 'expo-constants';

import { Platform } from 'react-native';

// Backend URL resolution
let currentBackendUrl = 'http://192.168.1.20:8000';
export const getBackendUrl = () => currentBackendUrl;
export const setBackendUrl = (url: string) => {
  currentBackendUrl = url.trim().replace(/\/$/, '');
  console.log("🚀 BACKEND_URL UPDATED TO:", currentBackendUrl);
};
export const BACKEND_URL = getBackendUrl(); // For backward compatibility if needed, but preferred is getBackendUrl()

let peerConnection: RTCPeerConnection | null = null;
let localStream: MediaStream | null = null;

export const initWebRTC = async (isFront = true): Promise<MediaStream> => {
  // 1. Get local camera stream
  const devices: any[] = await mediaDevices.enumerateDevices() as any[];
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
    } as any,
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

  // Wait for ICE gathering so the SDP actually contains the phone's networking candidates
  await new Promise<void>((resolve) => {
    if (peerConnection?.iceGatheringState === 'complete') {
      resolve();
    } else {
      const checkState = () => {
        if (peerConnection?.iceGatheringState === 'complete') {
          if (peerConnection) (peerConnection as any).onicegatheringstatechange = null;
          resolve();
        }
      };
      if (peerConnection) (peerConnection as any).onicegatheringstatechange = checkState;
      setTimeout(() => {
        if (peerConnection) (peerConnection as any).onicegatheringstatechange = null;
        resolve();
      }, 2000);
    }
  });

  const finalOffer = peerConnection.localDescription || offer;

  // 5. Signal the Backend to get the Answer
  const tryConnect = async (url: string): Promise<boolean> => {
    try {
      console.log(`📡 Attempting to connect to: ${url}/offer`);
      const response = await fetch(`${url}/offer`, {
        method: 'POST',
        headers: { 
          'Content-Type': 'application/json',
          'ngrok-skip-browser-warning': 'true'
        },
        body: JSON.stringify({
          sdp: finalOffer.sdp,
          type: finalOffer.type,
        }),
      });

      if (response.ok) {
        const answer = await response.json();
        await peerConnection?.setRemoteDescription(new RTCSessionDescription(answer));
        console.log("✅ WebRTC Connected to FastApi Backend!");
        return true;
      } else {
        const err = await response.text();
        console.error("❌ Backend WebRTC offer failed:", err);
        return false;
      }
    } catch (e) {
      console.error(`❌ Failed to reach FastApi /offer endpoint at ${url}:`, e);
      return false;
    }
  };

  let connected = await tryConnect(BACKEND_URL);

  if (!connected) {
    // Fallback prompt logic
    const promptForUrl = (): Promise<string | null> => {
      return new Promise((resolve) => {
        if (Platform.OS === 'ios') {
          const { Alert } = require('react-native');
          Alert.prompt(
            "Connection Failed",
            "Could not connect to local API. Enter ngrok URL:",
            [
              { text: "Cancel", onPress: () => resolve(null), style: "cancel" },
              { text: "Connect", onPress: (url: string) => resolve(url) }
            ],
            "plain-text",
            BACKEND_URL.includes('ngrok') ? BACKEND_URL : ""
          );
        } else {
          // Simplest fallback for Android without a custom modal
          // In a real app we'd use a Modal component, but for a demo patch:
          console.warn("Auto-prompt not fully supported on Android. Please update BACKEND_URL in webrtc.ts or use the Web App for remote demo.");
          resolve(null); 
        }
      });
    };

    const newUrl = await promptForUrl();
    if (newUrl) {
      setBackendUrl(newUrl);
      connected = await tryConnect(getBackendUrl());
      if (!connected) {
        const { Alert } = require('react-native');
        Alert.alert("Error", `Still could not connect to ${getBackendUrl()}`);
      }
    }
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
