import AsyncStorage from '@react-native-async-storage/async-storage';
import { RTCPeerConnection, RTCSessionDescription, mediaDevices, MediaStream } from 'react-native-webrtc';
import { Platform, Alert } from 'react-native';


// Backend URL resolution
const STORAGE_KEY = 'backend_url';
export const DEFAULT_BACKEND_URL = 'http://192.168.1.44:8000';
let currentBackendUrl = DEFAULT_BACKEND_URL;

// Initial load from storage
const loadPromise = AsyncStorage.getItem(STORAGE_KEY).then(val => {
  if (val) {
    currentBackendUrl = val;
    console.log("📍 UI: LOADED BACKEND_URL FROM STORAGE:", currentBackendUrl);
  }
  return currentBackendUrl;
});

export const ensureBackendUrlLoaded = () => loadPromise;

export const getBackendUrl = () => currentBackendUrl;
export const setBackendUrl = async (url: string) => {
  currentBackendUrl = url.trim().replace(/\/$/, '');
  console.log("🚀 BACKEND_URL UPDATED TO:", currentBackendUrl);
  try {
    await AsyncStorage.setItem(STORAGE_KEY, currentBackendUrl);
  } catch (e) {
    console.error("❌ Failed to save backend URL to storage:", e);
  }
};

const isAvailable = !!RTCPeerConnection && !!mediaDevices;

let peerConnection: RTCPeerConnection | null = null;
let localStream: MediaStream | null = null;

export const initWebRTC = async (isFront = true): Promise<MediaStream | null> => {
  if (!isAvailable) {
    console.warn('WebRTC is not available in this environment. Returning mock stream.');
    return {
       toURL: () => '',
       getTracks: () => [],
       release: () => {},
    } as any;
  }
  // Ensure we have the latest URL from storage before starting
  await ensureBackendUrlLoaded();

  // 1. Get local camera stream
  let stream: MediaStream;
  try {
    const devices: any[] = await mediaDevices.enumerateDevices() as any[];
  const videoSourceId = devices.find(
    (device: any) => device.kind === 'videoinput' && device.facing === (isFront ? 'front' : 'environment')
  );

    stream = await mediaDevices.getUserMedia({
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
    }) as MediaStream;

    localStream = stream as MediaStream;
  } catch (e) {
    console.warn("Failed to get local camera stream:", e);
    return null;
  }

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
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 15000); // 15s timeout

    try {
      console.log(`📡 Attempting to connect to: ${url}/offer (Timeout: 15s)`);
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
        signal: controller.signal,
      });

      clearTimeout(timeoutId);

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
    } catch (e: any) {
      clearTimeout(timeoutId);
      if (e.name === 'AbortError') {
        console.error(`❌ Connection to ${url}/offer timed out (5s)`);
      } else {
        console.error(`❌ Failed to reach FastApi /offer endpoint at ${url}:`, e);
      }
      return false;
    }
  };

  let connected = await tryConnect(getBackendUrl());

  if (!connected) {
    // Fallback prompt logic
    const promptForUrl = (): Promise<string | null> => {
      return new Promise((resolve) => {
        if (Platform.OS === 'ios') {
          Alert.prompt(
            "Connection Failed",
            "Could not connect to local API. Enter ngrok URL:",
            [
              { text: "Cancel", onPress: () => resolve(null), style: "cancel" },
              { text: "Connect", onPress: (url?: string) => resolve(url || null) }
            ],
            "plain-text",
            getBackendUrl().includes('ngrok') ? getBackendUrl() : ""
          );
        } else {
          Alert.alert(
            "Connection Failed",
            "Could not connect to the backend API. If you are using ngrok, please update the URL in Settings.",
            [
              { text: "Dismiss", onPress: () => resolve(null), style: "cancel" },
              { text: "Check Settings", onPress: () => resolve(null) } // index.tsx can handle redirect if needed, but for now we just notify
            ]
          );
        }
      });
    };

    const newUrl = await promptForUrl();
    if (newUrl) {
      setBackendUrl(newUrl);
      connected = await tryConnect(getBackendUrl());
      if (!connected) {
        Alert.alert("Error", `Still could not connect to ${getBackendUrl()}`);
      }
    }
  }

  return localStream;
};

export const cleanupWebRTC = () => {
  if (!isAvailable) return;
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
