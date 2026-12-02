import { acknowledgeComparisonPaint } from "@/components/dev/CameraComparePanel";
import { useEffect, useRef, useState, type ChangeEvent } from "react";
import "@/styles/camera.css";
import { Button } from "@/components/ui/Button";
import { Icon } from "@/components/ui/Icon";
import { Photo } from "@/components/ui/Photo";
import { useApp } from "@/context/AppContext";
import { typeLabel, usePlaces, type Place } from "@/data/places";
import { LOW_SCORE_WARNING, SINGLE_RESULT_MIN } from "@/lib/cameraConfig";
import {
  cameraErrorText,
  chooseCandidate,
  enterCamera,
  isSetupError,
  leaveCamera,
  resetScan,
  setOpenBuildingHandler,
  submitPhoto,
  useCameraState,
} from "@/lib/cameraStore";
import type { CameraCandidate } from "@/camera/connect-example.mjs";

const percent = (score: number) => `${Math.round(score * 100)}%`;

function describe(c: CameraCandidate, places: Place[]) {
  const serial = c.card_id ? Number(c.card_id.replace(/^b-/, "")) : NaN;
  const place = places.find((p) => p.serial === serial);
  return { name: place?.en ?? c.name_ko, ko: c.name_ko, type: place ? typeLabel(place.category) : "" };
}

export function Camera({ result }: { result?: "high" | "low" }) {
  const { go, goToPlace, ask } = useApp();
  const { places } = usePlaces();
  const cam = useCameraState();
  const comparing = new URLSearchParams(location.search).get("cameraCompare") === "1";
  const [noMatch, setNoMatch] = useState(false);

  const pick = useRef(goToPlace);
  pick.current = goToPlace;
  const cameraInput = useRef<HTMLInputElement>(null);
  const galleryInput = useRef<HTMLInputElement>(null);

  useEffect(() => {
    setOpenBuildingHandler(({ poiId }) => pick.current(poiId));
    enterCamera();
    return () => {
      setOpenBuildingHandler(null);
      leaveCamera();
    };
  }, []);

  const top = cam.candidates[0];
  useEffect(() => {
    setNoMatch(false);
    if (top && (!result || comparing)) go(top.score >= SINGLE_RESULT_MIN ? "T-21" : "T-22");
  }, [cam.candidates]);

  useEffect(() => {
    if (top && result === (top.score >= SINGLE_RESULT_MIN ? 'high' : 'low')) acknowledgeComparisonPaint();
  }, [result, cam.candidates]);

  const onFile = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (file) submitPhoto(file);
  };
  const retake = () => {
    resetScan();
    setNoMatch(false);
    go("T-20");
  };

  const photoBg = cam.photoUrl ? <><img className="cam-photo" src={cam.photoUrl} alt="" /><div className="cam-dim" /></> : null;
  const topBar = <div className="camera-top"><button onClick={() => go("T-10")} aria-label="Close"><Icon name="close" /></button><i /></div>;

  if (!result) {
    const preparing = cam.phase === "preparing";
    const status = cam.errorCode
      ? cameraErrorText(cam.errorCode)
      : cam.busy
        ? preparing ? "Setting up for the first time. This can take a few seconds." : "Recognizing your photo…"
        : preparing ? "Getting ready…" : "Take a clear photo of one building.";
    return <div className="camera-screen cam-live">
      {photoBg}{topBar}
      <div className="viewfinder"><span /><span /><span /><span /><p>Take a photo of a palace building</p></div>
      <p className="cam-status" role="status">{status}</p>
      {cam.errorCode && isSetupError(cam.errorCode) && <button className="cam-retry" onClick={() => enterCamera()}>Try again</button>}
      <button className="cam-gallery" disabled={cam.busy} onClick={() => galleryInput.current?.click()} aria-label="Choose from gallery">
        <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><rect x="3" y="3" width="18" height="18" rx="3" /><circle cx="8.5" cy="9" r="1.6" /><path d="M21 16l-5-5-8 9" /></svg>
      </button>
      <button className="shutter" disabled={cam.busy} onClick={() => cameraInput.current?.click()} aria-label="Take photo"><span /></button>
      <input ref={cameraInput} className="cam-input" type="file" accept="image/*" capture="environment" onChange={onFile} tabIndex={-1} />
      <input ref={galleryInput} className="cam-input" type="file" accept="image/*" onChange={onFile} tabIndex={-1} />
    </div>;
  }

  if (!top) {
    return <div className="camera-screen cam-live">
      {topBar}
      <div className="scan-sheet low"><div className="sheet-handle" />
        <h2 className="cam-h">No photo yet</h2>
        <p className="cam-sub">Take a photo of a palace building to identify it.</p>
        <div className="two-buttons"><Button onClick={() => go("T-20")}><Icon name="camera" /> Take a photo</Button><Button secondary onClick={() => go("T-11")}>Search the building list</Button></div>
      </div>
    </div>;
  }

  const noMatchPanel = <>
    <h2 className="cam-h">Not what you were looking for?</h2>
    <p className="cam-sub">We can identify 60 palace buildings. Try a clearer photo from the front, or find it in the list.</p>
    <div className="two-buttons"><Button onClick={retake}><Icon name="camera" /> Retake photo</Button><Button secondary onClick={() => go("T-11")}>Search the building list</Button></div>
    <button className="text-button cam-link" onClick={() => setNoMatch(false)}>Back to results</button>
  </>;
  const topInfo = describe(top, places);
  const others = cam.candidates.slice(1);
  const smallCards = others.map((c) => {
    const info = describe(c, places);
    return <button key={c.class_index} className="cam-small" onClick={() => chooseCandidate(c)}><strong>{info.name}</strong><small>{info.ko} · {percent(c.score)}</small></button>;
  });
  const errorLine = cam.errorCode ? <p className="cam-warning" role="alert">{cameraErrorText(cam.errorCode)}</p> : null;

  const otherPanel = <>
    <h2 className="cam-h">Not this building?</h2>
    <p className="cam-sub">High scores can be wrong too. Check the other candidates, try another photo, or choose from the list.</p>
    <div className="cam-small-row" style={{ marginBottom: 12 }}>{smallCards}</div>
    <div className="two-buttons"><Button onClick={retake}><Icon name="camera" /> Retake photo</Button><Button secondary onClick={() => go("T-11")}>Search the building list</Button></div>
    <button className="text-button cam-link" onClick={() => setNoMatch(false)}>Back to result</button>
  </>;

  if (result === "high") {
    return <div className="camera-screen cam-live">
      {photoBg}{topBar}
      <div className="scan-sheet"><div className="sheet-handle" />
        {noMatch ? otherPanel : <>
          <div className="match-row"><Photo label={topInfo.name} /><div><span className="match">Best match · {percent(top.score)}</span><h2>This is<br />{topInfo.name}</h2></div></div>
          <p className="cam-note">Score from the recognition model, not a guarantee.</p>
          {errorLine}
          <div className="two-buttons">
            <Button onClick={() => chooseCandidate(top)}><Icon name="play" /> Play guide</Button>
            <Button secondary onClick={() => { ask(`Tell me about ${topInfo.name}`); }}>Ask a question</Button>
          </div>
          <button className="text-button cam-link" onClick={() => setNoMatch(true)}>Not this building?</button>
        </>}
      </div>
    </div>;
  }

  const lowScore = top.score < LOW_SCORE_WARNING;
  return <div className="camera-screen cam-live">
    {photoBg}{topBar}
    <div className="scan-sheet low"><div className="sheet-handle" />
      {noMatch ? noMatchPanel : <>
        <h2 className="cam-h">Which one are you looking at?</h2>
        {lowScore
          ? <p className="cam-warning" role="alert">{"We're not sure. Check the candidates, try another photo, or choose from the list."}</p>
          : <p className="cam-sub">We found a few possible matches.</p>}
        {errorLine}
        <button className="cam-top-card" onClick={() => chooseCandidate(top)}>
          <Photo label={topInfo.name} />
          <span className="cam-card-text"><strong>{topInfo.name}</strong><small>{topInfo.ko}{topInfo.type ? ` · ${topInfo.type}` : ""}</small></span>
          <b className="cam-score">{percent(top.score)}</b>
        </button>
        <div className="cam-small-row">{smallCards}</div>
        <p className="cam-note">Scores come from the recognition model, not a guarantee.</p>
        <button className="text-button cam-link" onClick={() => setNoMatch(true)}>None of these</button>
      </>}
    </div>
  </div>;
}
