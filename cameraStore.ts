import { useSyncExternalStore } from "react";
import {
  createCameraFeature,
  type CameraCandidate,
  type CameraFeature,
  type CameraOpenInfo,
  type CameraStateInfo,
} from "@/camera/connect-example.mjs";


export type CameraPhase = "idle" | "preparing" | "ready" | "recognizing" | "error";

export type CameraSnapshot = {
  phase: CameraPhase;
  busy: boolean;
  candidates: CameraCandidate[];
  photoUrl: string | null;
  errorCode: string | null;
};

let snap: CameraSnapshot = { phase: "idle", busy: false, candidates: [], photoUrl: null, errorCode: null };
const listeners = new Set<() => void>();
function set(patch: Partial<CameraSnapshot>) {
  snap = { ...snap, ...patch };
  listeners.forEach((l) => l());
}
const subscribe = (cb: () => void) => {
  listeners.add(cb);
  return () => { listeners.delete(cb); };
};
export const useCameraState = () => useSyncExternalStore(subscribe, () => snap);

let openBuilding: ((info: CameraOpenInfo) => void) | null = null;
export const setOpenBuildingHandler = (fn: ((info: CameraOpenInfo) => void) | null) => { openBuilding = fn; };

function onState(s: CameraStateInfo) {
  switch (s.status) {
    case "downloading":
    case "initializing":
      set({ phase: "preparing" });
      break;
    case "fallback":
      if (snap.phase !== "recognizing") set({ phase: "preparing" });
      break;
    case "ready":
      set({ phase: "ready" });
      break;
    case "recognizing":
      set({ phase: "recognizing" });
      break;
    case "error":
      set({ phase: "error", busy: false, errorCode: snap.errorCode ?? (typeof s.code === "string" ? s.code : "ERROR") });
      break;
    case "disposed":
      set({ phase: "idle" });
      break;
  }
}

function onCandidates(candidates: CameraCandidate[]) {
  if (candidates.length > 0) {
    set({ candidates, busy: false, errorCode: null });
    if (import.meta.env.DEV) {
      console.info("[camera]", candidates.map((c) => `${c.name_ko} ${(c.score * 100).toFixed(1)}%`).join(" | "));
    }
  } else {
    set({ candidates });
  }
}

function onError(code: string, message: string) {
  console.warn("[camera]", code, message);
  set({ busy: false, errorCode: code });
}

function onOpenBuilding(info: CameraOpenInfo) {
  openBuilding?.(info);
}

let featurePromise: Promise<CameraFeature> | null = null;
function getFeature() {
  if (!featurePromise) {
    featurePromise = createCameraFeature({ onState, onCandidates, onOpenBuilding, onError }).catch((err) => {
      console.error("[camera] 만들기 실패", err);
      featurePromise = null;
      set({ phase: "error", busy: false, errorCode: "SETUP_FAILED" });
      throw err;
    });
  }
  return featurePromise;
}

function revokePhoto() {
  if (snap.photoUrl) URL.revokeObjectURL(snap.photoUrl);
}

export async function enterCamera() {
  if (new URLSearchParams(location.search).get("cameraCompare") === "1") return;
  set({ errorCode: null });
  try {
    const f = await getFeature();
    await f.enter();
  } catch {
    
  }
}


export function leaveCamera() {
  revokePhoto();
  set({ candidates: [], photoUrl: null, busy: false, errorCode: null });
  featurePromise?.then((f) => f.leave()).catch(() => {});
}


export async function submitPhoto(file: File) {
  revokePhoto();
  set({ photoUrl: URL.createObjectURL(file), busy: true, errorCode: null, candidates: [] });
  try {
    const f = await getFeature();
    await f.selectPhoto(file);
  } catch {
    set({ busy: false });
  }
}


export async function chooseCandidate(candidate: CameraCandidate) {
  try {
    const f = await getFeature();
    f.choose(candidate);
  } catch {
    
  }
}


export function resetScan() {
  revokePhoto();
  set({ candidates: [], photoUrl: null, busy: false, errorCode: null });
}

const SETUP_ERRORS = new Set(["SETUP_FAILED", "DOWNLOAD_FAILED", "PREPARE_FAILED", "MODEL_MISMATCH", "INVALID_MAPPING"]);

export const isSetupError = (code: string) => SETUP_ERRORS.has(code);

export function cameraErrorText(code: string): string {
  switch (code) {
    case "INVALID_IMAGE":
      return "Please choose a photo under 20 MB.";
    case "IMAGE_DECODE_FAILED":
      return "We couldn't read this photo. Try another one.";
    case "UNMAPPED_CARD":
      return "We couldn't match this building to a guide.";
    case "INFERENCE_FAILED":
    case "INVALID_OUTPUT":
      return "Recognition failed. Please try again.";
    default:
      return isSetupError(code)
        ? "The recognizer couldn't be set up. Check your connection and try again."
        : "Something went wrong. Please try again.";
  }
}

export async function releaseCameraForComparison() {
  const previous = featurePromise;
  featurePromise = null;
  if (previous) await (await previous).destroy();
}
export function showComparisonPhoto(file: File) {
  revokePhoto();
  set({ photoUrl: URL.createObjectURL(file), candidates: [], busy: true, errorCode: null });
}
export function showComparisonCandidates(candidates: CameraCandidate[]) {
  set({ candidates, busy: false, errorCode: null, phase: "ready" });
}
