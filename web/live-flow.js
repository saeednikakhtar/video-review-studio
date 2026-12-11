"use strict";

self.window = self;
importScripts("/vendor/jsfeat.min.js");

const HISTORY_SECONDS = 2.65;
const MAX_TRACKS = 24;
const MAX_COAST_SECONDS = 1.55;
const REACQUIRE_SECONDS = 1.8;
const WEAK_REFRESH_SECONDS = .95;
const DRONE_CHECK_INTERVAL = .065;
const DRONE_CONFIRMATION_AGE = 1.4;
let generation = 0, history = [], tracks = [], dormant = [], nextId = 1, scene = 0, shot = 0;
let upcomingCars = [];

function median(values) {
  const sorted = values.slice().sort((a, b) => a - b);
  return sorted[Math.floor(sorted.length / 2)];
}

function makeFrame(message, previous) {
  const { width, height } = message;
  const data = new Uint8Array(message.pixels);
  const gray = new jsfeat.matrix_t(width, height, jsfeat.U8_t | jsfeat.C1_t);
  jsfeat.imgproc.grayscale(data, width, height, gray);
  let brightness = 0;
  for (let i=0; i<width*height; i+=127) brightness += gray.data[i];
  let lightPixels = null;
  if (brightness/Math.ceil(width*height/127) < 70) {
    // Grayscale heavily favors green. Use the brightest channel only for
    // tracking an already detected light pattern as its LEDs change color.
    lightPixels = new Uint8Array(width*height);
    for (let i=0,j=0; i<lightPixels.length; i++,j+=4) lightPixels[i] = Math.max(data[j],data[j+1],data[j+2]);
  }
  let changed = 0, compared = 0;
  let motion = 0, leftMotion = 0, leftCount = 0;
  if (previous && previous.width === width && previous.height === height) {
    const old = previous.pyramid.data[0].data;
    for (let i = 0; i < width * height; i += 83) {
      const difference = Math.abs(gray.data[i] - old[i]);
      changed += difference > 48;
      motion += difference > 13;
      if (i % width < width/2) {
        leftCount++;
        leftMotion += difference > 13;
      }
      compared++;
    }
  }
  const cut = !compared || changed / compared > .62;
  if (cut) shot++;
  if (cut || message.time - previous.time > .36) scene++;
  const pyramid = new jsfeat.pyramid_t(3);
  pyramid.allocate(width, height, jsfeat.U8_t | jsfeat.C1_t);
  pyramid.build(gray, false);
  return { id: message.id, time: message.time, width, height, scene, shot, pyramid, lightPixels,
    settled: compared > 0 && motion/compared < .035,
    leftSettled: leftCount > 0 && leftMotion/leftCount < .045,
    rightSettled: compared > leftCount && (motion-leftMotion)/(compared-leftCount) < .045 };
}

function seed(frame, box, retain = []) {
  const { width, height, pyramid } = frame;
  const w = box[2] - box[0], h = box[3] - box[1];
  const x1 = Math.max(4, Math.ceil(box[0] + w * .08));
  const y1 = Math.max(4, Math.ceil(box[1] + h * .08));
  const x2 = Math.min(width - 4, Math.floor(box[2] - w * .08));
  const y2 = Math.min(height - 4, Math.floor(box[3] - h * .08));
  const step = Math.max(1, Math.floor(Math.min(w, h) / 13));
  const image = pyramid.data[0].data;
  const candidates = [];
  for (let y = y1; y < y2; y += step) {
    for (let x = x1; x < x2; x += step) {
      const i = y * width + x;
      let a = 0, b = 0, c = 0;
      for (const j of [i, i-1, i+1, i-width, i+width]) {
        const gx = image[j+1] - image[j-1];
        const gy = image[j+width] - image[j-width];
        a += gx * gx; b += gy * gy; c += gx * gy;
      }
      const score = (a*b - c*c) / Math.max(1, a+b);
      if (score > 90) candidates.push({ x, y, score });
    }
  }
  candidates.sort((a, b) => b.score - a.score);
  const selected = [];
  for (let i = 0; i < retain.length; i += 2) selected.push({ x: retain[i], y: retain[i+1] });
  const gap = Math.max(3, step * 1.4);
  for (const p of candidates) {
    if (selected.some(q => Math.abs(q.x-p.x) < gap && Math.abs(q.y-p.y) < gap)) continue;
    selected.push(p);
    if (selected.length >= 12) break;
  }
  return Float32Array.from(selected.flatMap(p => [p.x, p.y]));
}

function inside(x, y, box, padding) {
  return x >= box[0]-padding && x <= box[2]+padding && y >= box[1]-padding && y <= box[3]+padding;
}

function foreground(frame, box) {
  const [left,top,right,bottom] = box;
  const cx = (left+right)*.5, cy = (top+bottom)*.5;
  const w = right-left, h = bottom-top;
  if (Math.min(w,h) < 3 || cx < 1 || cy < 1 || cx >= frame.width-1 || cy >= frame.height-1) return null;
  const gray = frame.pyramid.data[0].data;
  const samples = new Float32Array(35);
  let k = 0, sum = 0, squares = 0;
  for (let row=-2; row<=2; row++) {
    const y = Math.round(cy+row*h*.17);
    if (y < 0 || y >= frame.height) return null;
    for (let col=-3; col<=3; col++) {
      const x = Math.round(cx+col*w*.119);
      if (x < 0 || x >= frame.width) return null;
      const v = gray[y*frame.width+x];
      samples[k++] = v;
      sum += v;
      squares += v*v;
    }
  }
  const mean = sum/k, spread = Math.sqrt(Math.max(0,squares/k-mean*mean));
  if (spread < 5) return null;
  for (let i=0; i<k; i++) samples[i] = (samples[i]-mean)/spread;
  return { samples, spread, mean };
}

function similarity(anchor, current, minimumSpread) {
  if (!anchor || !current || current.spread < anchor.spread*minimumSpread) return -1;
  let score = 0;
  for (let i=0; i<current.samples.length; i++) score += current.samples[i]*anchor.samples[i];
  return score/current.samples.length;
}

function sameParkedCar(object, frame) {
  if (object.label !== "Car" || !object.carAppearance || !staticBackground(object.box,frame)) return false;
  const now = foreground(frame,object.box);
  return similarity(object.carAppearance,now,.72) > .91 &&
    Math.abs(now.mean-object.carAppearance.mean) < 19;
}

function verifyForeground(object, frame) {
  if (object.label !== "Drone") return object;
  if (frame.time-object.anchorTime > DRONE_CONFIRMATION_AGE) return null;
  const [left,top,right,bottom] = object.box;
  const padX = Math.max(2,(right-left)*.13), padY = Math.max(2,(bottom-top)*.22);
  const atEdge = left < padX || top < padY || right > frame.width-padX || bottom > frame.height-padY;
  if (atEdge && frame.time-object.anchorTime > .09) {
    const outward = (left < padX && object.vx < -18) || (right > frame.width-padX && object.vx > 18) ||
                    (top < padY && object.vy < -18) || (bottom > frame.height-padY && object.vy > 18);
    if (outward) return null;
  }
  if (frame.time-object.appearanceTime < DRONE_CHECK_INTERVAL) return object;
  const box = object.box;
  const margin = Math.min(3, Math.max(1,(box[2]-box[0])*.13));
  let best = -1;
  if (object.anchor) {
    const recent = !atEdge && object.recentAppearance && frame.time-object.recentAppearance.time < .24
      ? object.recentAppearance.signature : null;
    for (const [x,y] of [[0,0],[-margin,0],[margin,0],[0,-margin],[0,margin]]) {
      const current = foreground(frame, box.map((v,i) => v+(i%2 ? y : x)));
      best = Math.max(best, similarity(object.anchor, current, atEdge ? .60 : .35));
      const score = similarity(recent,current,.50);
      if (score > .53) best = Math.max(best, score);
    }
  }
  const small = Math.min(right-left,bottom-top) < 22;
  const valid = best >= (atEdge ? .52 : small && !frame.settled ? .28 : .33);
  const missed = valid ? 0 : (object.appearanceMisses ?? 0)+1;
  if (atEdge && !valid && frame.time-object.anchorTime >= .15) return null;
  const tolerated = !staticBackground(box,frame) && object.independent ? 4 : small && !frame.settled ? 3 : 2;
  if (missed >= tolerated && frame.time-object.anchorTime > (object.anchor ? .15 : .40)) return null;
  return { ...object, appearanceTime: frame.time, appearanceMisses: missed };
}

function localMotion(box, prev, frame) {
  const [left,top,right,bottom] = box;
  const old = prev.pyramid.data[0].data, current = frame.pyramid.data[0].data;
  let changed = 0;
  for (let yi=1; yi<=7; yi++) {
    const y = Math.max(0, Math.min(frame.height-1, Math.round(top+(bottom-top)*yi/8)));
    for (let xi=1; xi<=9; xi++) {
      const x = Math.max(0, Math.min(frame.width-1, Math.round(left+(right-left)*xi/10)));
      const i = y*frame.width+x;
      if (Math.abs(current[i]-old[i]) > 11) changed++;
    }
  }
  return changed;
}

function staticBackground(box, frame) {
  return frame.settled || (box[2] < frame.width*.51 && frame.leftSettled) ||
         (box[0] > frame.width*.49 && frame.rightSettled);
}

function stillAircraft(object, frame, delayed = false) {
  const { anchor, box, score } = object;
  if (!anchor || score < (delayed ? .72 : .64) ||
      frame.time-object.anchorTime > (delayed ? HISTORY_SECONDS : .82) ||
      Math.min(box[2]-box[0],box[3]-box[1]) < 12 ||
      box[0] < 4 || box[1] < 4 || box[2] > frame.width-4 || box[3] > frame.height-4) return false;
  const current = foreground(frame,box);
  return current && Math.abs(current.mean-anchor.mean) <= (delayed ? 10 : 15) &&
    current.spread <= anchor.spread*(delayed ? 1.30 : 1.65) &&
    similarity(anchor,current,delayed ? .76 : .64) >= (delayed ? .89 : .78);
}

function darkSignature(frame, box) {
  if (!frame.lightPixels) return null;
  const [left,top,right,bottom] = box;
  const pixels = frame.lightPixels;
  const values = new Uint8Array(77);
  for (let row=0; row<7; row++) {
    const y = Math.round(top+(bottom-top)*(row+.5)/7);
    for (let col=0; col<11; col++) {
      const x = Math.round(left+(right-left)*(col+.5)/11);
      if (x < 1 || y < 1 || x >= frame.width-1 || y >= frame.height-1) return null;
      const index = y*frame.width+x;
      values[row*11+col] = Math.max(pixels[index],pixels[index-1],pixels[index+1],
                                    pixels[index-frame.width],pixels[index+frame.width]);
    }
  }
  const floor = values.slice().sort()[38];
  if (floor > 55) return null;
  const profile = Float32Array.from(values,value => Math.max(0,value-floor-13));
  const total = profile.reduce((sum,value) => sum+value*value,0);
  return total >= 4000 ? { profile, total } : null;
}

function recoverDarkAircraft(object, frame, dt, maxJump) {
  const anchor = object.dark;
  if (!anchor || object.score < .64 || frame.time-object.anchorTime > HISTORY_SECONDS) return null;
  const [left,top,right,bottom] = object.box;
  const w = right-left, h = bottom-top;
  const step = Math.max(1,Math.min(3,Math.floor(h/8)));
  const predictedX = Math.max(-maxJump,Math.min(maxJump,(object.vx || 0)*dt));
  const predictedY = Math.max(-maxJump,Math.min(maxJump,(object.vy || 0)*dt));
  const search = Math.min(maxJump,Math.max(3,Math.ceil(h*.40+dt*27)));
  const range = Math.ceil(search/step)*step;
  const peaks = [];
  let best = null;
  for (let y=-range; y<=range; y+=step) {
    for (let x=-range; x<=range; x+=step) {
      const dx = x+predictedX, dy = y+predictedY;
      const box = [left+dx,top+dy,right+dx,bottom+dy];
      if (box[0] < 4 || box[1] < 4 || box[2] > frame.width-4 || box[3] > frame.height-4) continue;
      const current = darkSignature(frame,box);
      if (!current || current.total < anchor.total*.26 || current.total > anchor.total*4.5) continue;
      let product = 0;
      for (let i=0; i<anchor.profile.length; i++) product += anchor.profile[i]*current.profile[i];
      const score = product/Math.sqrt(anchor.total*current.total)-.008*Math.hypot(x,y);
      if (score < .65) continue;
      const match = { score, box, dx, dy };
      peaks.push(match);
      if (!best || score > best.score) best = match;
    }
  }
  if (!best || peaks.some(p => p.score > best.score-.055 &&
      Math.hypot(p.dx-best.dx,p.dy-best.dy) > Math.max(4,Math.min(w,h)*.24))) return null;
  const maximumVelocity = 58;
  const velocity = delta => Math.max(-maximumVelocity,Math.min(maximumVelocity,delta/Math.max(.033,dt)));
  return { ...object, box: best.box, points: seed(frame,best.box), seeded: frame.time,
    lastFlow: frame.time, lastLocalMotion: frame.time, appearanceTime: frame.time, appearanceMisses: 0,
    vx: velocity(best.dx), vy: velocity(best.dy) };
}

function verifyMotion(object, prev, frame) {
  if (!object || object.label !== "Drone") return object;
  if (!staticBackground(object.box,frame)) return { ...object, movingOnStillFrame: false, lastLocalMotion: frame.time };
  const changed = localMotion(object.box,prev,frame);
  if (changed >= 4) return { ...object, movingOnStillFrame: true, lastLocalMotion: frame.time };
  if (frame.time-object.lastLocalMotion > .19 && frame.time-object.anchorTime > .19 &&
      (object.movingOnStillFrame || Math.hypot(object.vx ?? 0,object.vy ?? 0) < 3) &&
      !stillAircraft(object,frame)) return null;
  return object;
}

function recoverPatch(object, prev, frame) {
  const elapsed = frame.time-object.seen;
  if (elapsed > .65 || frame.time-(object.lastFlow ?? object.seen) > .16) return null;
  const [left,top,right,bottom] = object.box;
  const x = Math.round((left+right)*.5), y = Math.round((top+bottom)*.5);
  const rx = Math.min(20,Math.round((right-left)*.39)), ry = Math.min(16,Math.round((bottom-top)*.39));
  if (rx < 3 || ry < 2 || x-rx < 0 || y-ry < 0 || x+rx >= prev.width || y+ry >= prev.height) return null;
  const referenceImage = prev.pyramid.data[0].data, image = frame.pyramid.data[0].data;
  const samples = [], dt = frame.time-prev.time;
  const vx = Math.round((object.vx ?? 0)*dt), vy = Math.round((object.vy ?? 0)*dt);
  let total = 0, squares = 0;
  for (let dy=-ry; dy<=ry; dy+=Math.max(1,Math.floor(ry/3))) {
    for (let dx=-rx; dx<=rx; dx+=Math.max(1,Math.floor(rx/3))) {
      const offset = dy*prev.width+dx, value = referenceImage[y*prev.width+x+offset];
      total += value;
      squares += value*value;
      samples.push([offset,value]);
    }
  }
  const count = samples.length, norm = squares-total*total/count;
  if (norm < count*82) return null;
  const aircraft = object.label === "Drone";
  const range = Math.min(aircraft ? 17 : 12, Math.max(4, Math.ceil(Math.max(rx,ry)*.38 +
                Math.hypot(vx,vy)*.32 + (aircraft ? dt*32 : 0))));
  let best = .87, runnerUp = 0, match;
  const votes = [];
  for (let dy=vy-range; dy<=vy+range; dy++) {
    if (y+dy-ry < 0 || y+dy+ry >= frame.height) continue;
    for (let dx=vx-range; dx<=vx+range; dx++) {
      if (x+dx-rx < 0 || x+dx+rx >= frame.width) continue;
      const index = (y+dy)*frame.width+x+dx;
      let sum=0, ss=0, cross=0;
      for (const [offset,value] of samples) {
        const pixel = image[index+offset];
        sum += pixel;
        ss += pixel*pixel;
        cross += pixel*value;
      }
      const correlation = (cross-total*sum/count)/Math.sqrt(norm*Math.max(1,ss-sum*sum/count));
      votes.push([dx,dy,correlation]);
      const score = correlation-.006*Math.hypot(dx-vx,dy-vy);
      if (score > best) { best=score; match=[dx,dy]; }
    }
  }
  if (!match) return null;
  for (const [dx,dy,score] of votes) {
    if (Math.hypot(dx-match[0],dy-match[1]) > 3) runnerUp = Math.max(runnerUp,score);
  }
  if (runnerUp > best-.04) return null;
  const box = object.box.map((v,i) => v+match[i%2]);
  if (!aircraft) return { ...object, box, seeded: frame.time, lastFlow: frame.time,
    vx: match[0]/Math.max(.016,dt), vy: match[1]/Math.max(.016,dt), points: seed(frame,box) };
  const recovered = { ...object, box, seeded: frame.time, points: seed(frame,box),
    vx: match[0]/Math.max(.016,dt), vy: match[1]/Math.max(.016,dt) };
  // Patch recovery is useful through a blur, but every recovered position still
  // needs to agree with the confirmed appearance before it can stay visible.
  return { ...recovered, appearanceTime: -Infinity };
}

function recoverAircraft(object, prev, frame) {
  if (!object.anchor || frame.time-object.anchorTime > .90 || frame.time-prev.time > .12) return null;
  const [left,top,right,bottom] = object.box;
  const cx = (left+right)*.5, cy = (top+bottom)*.5;
  const hw = (right-left)*.5, hh = (bottom-top)*.5;
  if (left < 4 || top < 4 || right > frame.width-4 || bottom > frame.height-4) return null;
  const dt = Math.max(.016,frame.time-prev.time);
  const vx = Math.max(-14,Math.min(14,(object.vx ?? 0)*dt));
  const vy = Math.max(-14,Math.min(14,(object.vy ?? 0)*dt));
  const range = Math.min(14,Math.max(6,Math.ceil(hh*.35+dt*75)));
  const x = Math.round(cx+vx), y = Math.round(cy+vy);
  const still = staticBackground(object.box,frame);
  let best = .58, match = null;
  const peaks = [];
  // A motion search is useful only when the image still matches the
  // last detector-confirmed appearance. Never carry a guessed box ahead.
  for (let dy=-range; dy<=range; dy+=2) {
    for (let dx=-range; dx<=range; dx+=2) {
      for (const scale of [.93,1,1.07]) {
        const u=x+dx, v=y+dy, w=hw*scale, h=hh*scale;
        const box = [u-w,v-h,u+w,v+h];
        if (box[0] < 4 || box[1] < 4 || box[2] > frame.width-4 || box[3] > frame.height-4) continue;
        const score = similarity(object.anchor,foreground(frame,box),.50)-.006*Math.hypot(dx,dy);
        if (score < .56) continue;
        peaks.push({ u,v,score });
        if (score <= best || (still && localMotion(box,prev,frame) < 5)) continue;
        best = score;
        match = { u,v,box };
      }
    }
  }
  if (!match || peaks.some(p => p.score > best-.075 && Math.hypot(p.u-match.u,p.v-match.v) > Math.max(4,hh*.55))) return null;
  return { ...object, box: match.box, vx:(match.u-cx)/dt, vy:(match.v-cy)/dt, lastFlow: frame.time,
    seeded: frame.time, points: seed(frame,match.box), appearanceTime: frame.time, appearanceMisses: 0 };
}

function backgroundPoints(frame, box) {
  const [left,top,right,bottom] = box;
  const hw = (right-left)*.5, hh = (bottom-top)*.5;
  const cx = left+hw, cy = top+hh;
  const patches = [[-1.6,-.75],[-1.6,.75],[1.6,-.75],[1.6,.75],[0,-1.8],[0,1.8]];
  return patches.flatMap(([dx,dy]) => {
    const x = cx+dx*Math.max(hw,10), y = cy+dy*Math.max(hh,8);
    return Array.from(seed(frame,[x-5,y-5,x+5,y+5]).slice(0,2));
  });
}

function advance(objects, prev, frame) {
  if (!objects.length || prev.scene !== frame.scene) return [];
  const surroundings = objects.map(object => object.label === "Drone" && !staticBackground(object.box,frame)
    ? backgroundPoints(prev,object.box) : []);
  const all = objects.flatMap((object,i) => [...object.points,...surroundings[i]]);
  const start = Float32Array.from(all), moved = new Float32Array(start.length), back = new Float32Array(start.length);
  const points = start.length / 2, valid = new Uint8Array(points), reverse = new Uint8Array(points);
  const lk = jsfeat.optical_flow_lk.track;
  if (points) {
    lk(prev.pyramid, frame.pyramid, start, moved, points, 15, 14, valid, .02, .0002);
    lk(frame.pyramid, prev.pyramid, moved, back, points, 15, 14, reverse, .02, .0002);
  }
  let index = 0;
  const kept = [];
  for (let k=0; k<objects.length; k++) {
    const object = objects[k];
    const dx = [], dy = [], next = [], previousPoints = [];
    for (let i = 0; i < object.points.length; i += 2, index++) {
      const j = index * 2, x = moved[j], y = moved[j+1];
      if (!valid[index] || !reverse[index] ||
          Math.hypot(back[j]-start[j], back[j+1]-start[j+1]) > 1.7 ||
          x < 3 || y < 3 || x >= frame.width-3 || y >= frame.height-3) continue;
      dx.push(x-start[j]); dy.push(y-start[j+1]); next.push([x,y]); previousPoints.push([start[j],start[j+1]]);
    }
    const bgX = [], bgY = [];
    for (let i=0; i<surroundings[k].length; i+=2,index++) {
      const j = index*2;
      if (!valid[index] || !reverse[index] || Math.hypot(back[j]-start[j],back[j+1]-start[j+1]) > 1.4) continue;
      bgX.push(moved[j]-start[j]);
      bgY.push(moved[j+1]-start[j+1]);
    }
    if (frame.time - object.seen > MAX_COAST_SECONDS) continue;
    const recover = () => object.label === "Drone"
      ? recoverDarkAircraft(object,frame,frame.time-prev.time,8) || recoverAircraft(object,prev,frame) : null;
    const minPoints = object.label === "Drone" && Math.min(object.box[2]-object.box[0],object.box[3]-object.box[1]) < 22 ? 2 : 3;
    if (dx.length < minPoints || dx.length < object.points.length / 5) {
      const settled = sameParkedCar(object,frame) ||
        (object.label === "Drone" && staticBackground(object.box,frame) && stillAircraft(object,frame));
      const recovered = settled ? { ...object, vx: 0, vy: 0, points: seed(frame,object.box) }
        : recover() || recoverPatch(object,prev,frame);
      const verified = recovered && verifyForeground(recovered,frame);
      const supported = verifyMotion(verified,prev,frame);
      if (supported) kept.push(supported);
      continue;
    }
    let shiftX = median(dx), shiftY = median(dy);
    let independent = false;
    if (bgX.length >= 5) {
      const bx = median(bgX), by = median(bgY);
      const spread = median(bgX.map((x,i) => Math.hypot(x-bx,bgY[i]-by)));
      const threshold = Math.max(1.05,spread*2.8);
      const groups = dx.map((x,i) => dx.flatMap((u,j) => Math.hypot(x-u,dy[i]-dy[j]) < 1.5 ? [j] : []))
        .filter(group => group.length >= 3)
        .map(group => ({ x: median(group.map(i=>dx[i])), y: median(group.map(i=>dy[i])), count: group.length }))
        .filter(group => Math.hypot(group.x-bx,group.y-by) > threshold);
      groups.sort((a,b) => b.count-a.count);
      if (groups.length) {
        const best = groups[0];
        shiftX = best.x;
        shiftY = best.y;
        independent = true;
      }
    }
    const centerX = (object.box[0]+object.box[2])*.5;
    const centerY = (object.box[1]+object.box[3])*.5;
    const halfWidth = (object.box[2]-object.box[0])*.5;
    const halfHeight = (object.box[3]-object.box[1])*.5;
    const ratios = [];
    for (let i = 0; i < next.length; i++) {
      const [x,y] = previousPoints[i], [u,v] = next[i];
      const r = Math.hypot(x-centerX,y-centerY);
      if (r > Math.max(4, Math.min(halfWidth,halfHeight)*.45)) {
        ratios.push(Math.hypot(u-centerX-shiftX,v-centerY-shiftY)/r);
      }
    }
    const scale = ratios.length >= 5 ? Math.min(1.05,Math.max(.95,median(ratios))) : 1;
    const cx = centerX+shiftX, cy = centerY+shiftY;
    const box = [cx-halfWidth*scale,cy-halfHeight*scale,cx+halfWidth*scale,cy+halfHeight*scale];
    const tolerance = Math.max(2.2, Math.min(box[2]-box[0], box[3]-box[1]) * .15);
    const stable = next.filter(([x,y], i) => Math.hypot(dx[i]-shiftX, dy[i]-shiftY) <= (independent ? 1.6 : tolerance) &&
                                          inside(x,y,box,1)).flat();
    if (stable.length < minPoints * 2) {
      const recovered = recover() || recoverPatch(object,prev,frame);
      const verified = recovered && verifyForeground(recovered,frame);
      const supported = verifyMotion(verified,prev,frame);
      if (supported) kept.push(supported);
      continue;
    }
    const timeStep = Math.max(.016,frame.time-prev.time);
    const vx = shiftX/timeStep, vy = shiftY/timeStep;
    const reseed = !independent && stable.length < 16 && frame.time - object.seeded >= .12 && frame.time - object.seen < .85;
    const points = reseed ? seed(frame, box, stable) : Float32Array.from(stable);
    const leading = Math.min(1, timeStep / .06);
    const updated = { ...object, box, points, independent, lastFlow: frame.time, seeded: reseed ? frame.time : object.seeded,
      vx: (object.vx ?? vx) * (1-leading) + vx * leading,
      vy: (object.vy ?? vy) * (1-leading) + vy * leading };
    let verified = verifyForeground(updated, frame);
    if (object.label === "Drone" && (!verified || verified.appearanceMisses > 0)) {
      const recovered = recoverPatch(object,prev,frame);
      const checked = recovered && verifyForeground(recovered,frame);
      if (checked && !checked.appearanceMisses) verified = checked;
      else verified = recover() || verified;
    }
    const supported = verifyMotion(verified,prev,frame);
    if (supported) {
      if (object.label === "Drone" && halfHeight >= 15 && stable.length >= 10 &&
          !supported.appearanceMisses && frame.time-object.anchorTime <= .95 &&
          (!object.recentAppearance || frame.time-object.recentAppearance.time >= DRONE_CHECK_INTERVAL)) {
        const signature = foreground(frame,supported.box);
        if (similarity(object.anchor,signature,.50) > .40 ||
            similarity(object.recentAppearance?.signature,signature,.50) > .70) {
          supported.recentAppearance = { signature, time: frame.time };
        }
      }
      kept.push(supported);
    }
  }
  return kept;
}

function overlap(a, b) {
  const area = p => (p[2]-p[0])*(p[3]-p[1]);
  const intersection = Math.max(0, Math.min(a[2], b[2])-Math.max(a[0], b[0])) *
                       Math.max(0, Math.min(a[3], b[3])-Math.max(a[1], b[1]));
  return intersection / Math.max(1, area(a)+area(b)-intersection);
}

function association(a,b,time) {
  if (a.label !== b.label) return 0;
  const age = Math.max(0, time - (b.lost ?? time));
  const drift = Math.min(age,.3);
  const box = b.box.map((v,i) => v + drift * ((i % 2 ? b.vy : b.vx) || 0));
  const iou = overlap(a.box,box);
  if (iou >= .22 || age > .95) return iou;
  const size = p => [p[2]-p[0],p[3]-p[1]];
  const [aw,ah] = size(a.box), [bw,bh] = size(box);
  const ratio = (aw*ah)/Math.max(1,bw*bh);
  const range = Math.max(3,Math.min(Math.hypot(aw,ah),Math.hypot(bw,bh)) * (age ? .34 : .22));
  const distance = Math.hypot(a.box[0]+a.box[2]-box[0]-box[2],a.box[1]+a.box[3]-box[1]-box[3])*.5;
  return ratio > .52 && ratio < 1.92 && distance < range ? .23 + .14 * (1-distance/range) : iou;
}

function accept(message) {
  const index = history.findIndex(frame => frame.id === message.id);
  if (index < 0) return false;
  const source = history[index], current = history.at(-1);
  if (source.shot !== current.shot) return false;
  const canReplay = source.scene === current.scene && current.time-source.time < MAX_COAST_SECONDS;
  const aircraft = message.objects.filter(object => object.class === "Drone" && object.strong !== false).slice(0,6);
  const selected = new Set(aircraft);
  // Dense traffic can otherwise fill the entire tracking budget before the drone is considered.
  for (const object of message.objects) {
    if (selected.size === MAX_TRACKS) break;
    if (object.strong !== false || tracks.some(track => track.label === object.class)) selected.add(object);
  }
  // When the same car has been followed continuously since the sampled
  // frame, its current position is already known. Avoid running a second LK
  // pass over the entire parking lot while video frames wait in the queue.
  const continuous = [];
  const usedIds = new Set();
  const active = new Map(tracks.map(track => [track.id, track]));
  const sampledCars = source.cars || [];
  let found = [];
  for (const object of selected) {
    const box = object.box.map((v,i) => v * (i % 2 ? source.height : source.width));
    if (object.class === "Car" && canReplay && sampledCars.length) {
      let best = .58, match = null;
      for (const entry of sampledCars) {
        if (usedIds.has(entry.id) || !active.has(entry.id)) continue;
        const score = overlap(box,entry.box);
        if (score > best) { best = score; match = entry; }
      }
      if (match) {
        const car = active.get(match.id);
        // A dormant ID may have been reused after a gap. Only reuse motion
        // from the same uninterrupted observation.
        if (car.segment === match.segment) {
          usedIds.add(car.id);
          const fitted = box.map((v,i) => {
            const axis = i % 2;
            const scale = (car.box[axis+2]-car.box[axis]) / Math.max(1,match.box[axis+2]-match.box[axis]);
            return car.box[axis]+(v-match.box[axis])*scale;
          });
          continuous.push({ ...car, box: fitted, score: object.confidence, strong: object.strong !== false,
            carAppearance: foreground(source,box), seen: source.time, candidate: object });
          continue;
        }
      }
    }
    const prior = history[index-1];
    const movingOnStillFrame = object.class === "Drone" && staticBackground(box,source) && prior?.scene === source.scene &&
                               localMotion(box,prior,source) >= 5;
    found.push({ label: object.class, score: object.confidence, strong: object.strong !== false,
      box, seen: source.time, seeded: source.time, points: seed(source,box), candidate: object,
      carAppearance: object.class === "Car" ? foreground(source,box) : null,
      anchor: object.class === "Drone" ? foreground(source,box) : null, anchorTime: source.time,
      dark: object.class === "Drone" && object.strong !== false ? darkSignature(source,box) : null,
      appearanceTime: source.time, appearanceMisses: 0, movingOnStillFrame, lastLocalMotion: source.time });
  }
  const detected = found;
  // Replay short steps from the exact sampled frame so a late reply never
  // paints its old positions over a moving image.
  for (let i = index; canReplay && i < history.length - 1 && found.length;) {
    const next = Math.min(i+3, history.length-1);
    const vehicles = found.filter(object => object.label !== "Drone");
    const advanced = advance(vehicles, history[i], history[next]);
    const aircraft = found.filter(object => object.label === "Drone");
    // Consecutive frames keep rapid perspective changes within the tracker's search window.
    let slower = aircraft;
    for (let j=i; j<next && slower.length; j++) slower = advance(slower,history[j],history[j+1]);
    let missing = [];
    if (advanced.length < vehicles.length && next > i+1) {
      const progressed = new Set(advanced.map(object => object.candidate));
      missing.push(...vehicles.filter(object => !progressed.has(object.candidate)));
    }
    if (next > i+1) {
      for (let j=i; j<next && missing.length; j++) missing = advance(missing,history[j],history[j+1]);
    } else missing = [];
    found = slower.concat(missing,advanced);
    i = next;
  }
  if (!canReplay) found = [];
  found.push(...continuous);
  // A parked or hovering subject can still match the latest pixels when CPU
  // or decoding stalls interrupt optical flow. Validate it in the current shot.
  const progressed = new Set(found.map(object => object.candidate));
  for (const object of detected) {
    if (progressed.has(object.candidate) || !object.strong) continue;
    const age = current.time-source.time;
    if (object.label === "Car") {
      if (age <= MAX_COAST_SECONDS && sameParkedCar(object,current)) {
        found.push({ ...object, seeded: current.time, points: seed(current,object.box), vx: 0, vy: 0 });
      }
      continue;
    }
    const match = age >= .06 && recoverDarkAircraft(object,current,age,35);
    if (match) {
      found.push(match);
    } else if (staticBackground(object.box,current) && stillAircraft(object,current,true)) {
      found.push({ ...object, seen: current.time, seeded: current.time, points: seed(current,object.box),
        appearanceTime: current.time, lastLocalMotion: current.time, anchorTime: current.time, vx: 0, vy: 0 });
    }
  }
  if (!found.length) return false;
  const remaining = new Set([...tracks,...dormant]);
  const fresh = [];
  for (const strong of [true,false]) {
    const pending = new Set(found.filter(object => object.strong === strong));
    const pairs = [];
    for (const object of pending) {
      for (const other of remaining) {
        // A weak detection may refresh an active ID for a bounded time. It cannot create one.
        if (!strong && (other.lost != null || source.time - other.confirmed > WEAK_REFRESH_SECONDS)) continue;
        const score = association(object, other, current.time) - (other.lost == null ? 0 : .035);
        if (score > (strong ? .22 : .39)) pairs.push({ object, other, score });
      }
    }
    pairs.sort((a,b) => b.score-a.score);
    for (const { object, other, score } of pairs) {
      if (!pending.has(object) || !remaining.has(other)) continue;
      pending.delete(object);
      remaining.delete(other);
      const weight = strong ? .84 : .48;
      const box = score > .45 ? object.box.map((v,i) => weight*v + (1-weight)*other.box[i]) : object.box;
      const updated = { ...object, box, id: other.id, segment: other.lost == null ? other.segment : current.id,
        confirmed: strong ? source.time : other.confirmed };
      if (!strong && object.label === "Drone") {
        updated.anchor = other.anchor;
        updated.dark = other.dark;
        updated.anchorTime = other.anchorTime;
        updated.lastLocalMotion = Math.max(object.lastLocalMotion,other.lastLocalMotion);
        updated.movingOnStillFrame ||= other.movingOnStillFrame;
        updated.appearanceTime = -Infinity;
        const checked = verifyForeground(updated,current);
        if (checked && !checked.appearanceMisses) fresh.push(checked);
        else remaining.add(other);
      } else fresh.push(updated);
    }
    if (strong) {
      for (const object of pending) fresh.push({ ...object, id: nextId++, segment: current.id, confirmed: source.time });
    }
  }
  dormant = dormant.filter(object => remaining.has(object));
  tracks = fresh.concat([...remaining].filter(object => object.lost == null && current.time - object.seen < 1.25 &&
                                 !fresh.some(newer => newer.label === object.label && overlap(object.box, newer.box) > .12)))
                .slice(0,MAX_TRACKS);
  return true;
}

function carsBetweenMeasurements(frame) {
  upcomingCars = upcomingCars.filter(packet => packet.time > frame.time);
  const next = upcomingCars[0];
  if (!next || !dormant.length) return [];
  const boxes = next.boxes.map(box => box.map((v,i) => v*(i%2 ? frame.height : frame.width)));
  const added = [];
  for (const car of dormant) {
    if (car.label !== "Car" || !car.carAppearance || next.time-car.lost > .6 || frame.time-car.lost > .35) continue;
    let best = .52, index = -1;
    for (let i=0; i<boxes.length; i++) {
      const score = overlap(car.box,boxes[i]);
      if (score > best) { best = score; index = i; }
    }
    if (index < 0) continue;
    const fraction = Math.min(1,Math.max(0,(frame.time-car.lost)/(next.time-car.lost)));
    const box = car.box.map((v,i) => v+(boxes[index][i]-v)*fraction);
    if (tracks.some(t=>t.label==="Car" && overlap(t.box,box)>.42) ||
        added.some(t=>overlap(t.box,box)>.42)) continue;
    if (similarity(car.carAppearance,foreground(frame,box),.65)<.78) continue;
    added.push({...car,box,vx:0,vy:0});
    boxes.splice(index,1);
    if (tracks.length+added.length>=MAX_TRACKS || !boxes.length) break;
  }
  return added;
}

function send(ack = null) {
  const frame = history.at(-1);
  const visible = frame && tracks.length<MAX_TRACKS && upcomingCars.length ?
    tracks.concat(carsBetweenMeasurements(frame)) : tracks;
  postMessage({ generation, ack, time: frame?.time,
    tracks: frame ? visible.map(object => ({ id: object.id, label: object.label, score: object.score,
      velocity: frame.time - (object.lastFlow ?? -Infinity) < .07 ? [object.vx/frame.width, object.vy/frame.height] : null,
      box: object.box.map((v,i) => v / (i % 2 ? frame.height : frame.width)) })) : [] });
}

let sampleContext;
function readSurface({surface, width, height}) {
  try {
    if (!sampleContext || sampleContext.canvas.width !== width || sampleContext.canvas.height !== height) {
      sampleContext = new OffscreenCanvas(width, height).getContext("2d", {alpha:false, willReadFrequently:true});
    }
    sampleContext.drawImage(surface, 0, 0, width, height);
    return sampleContext.getImageData(0, 0, width, height).data.buffer;
  } finally {
    surface.close();
  }
}

onmessage = ({ data }) => {
  if (data.type === "reset") {
    generation = data.generation; history = []; tracks = []; dormant = []; upcomingCars = []; nextId = 1;
    return;
  }
  if (data.generation !== generation) {
    data.surface?.close();
    return;
  }
  if (data.type === "fileVehicles") {
    upcomingCars.push({time:data.time,boxes:data.boxes});
    upcomingCars = upcomingCars.slice(-5);
    return;
  }
  if (data.type === "detect") {
    accept(data);
    send();
    return;
  }
  if (data.surface) {
    try {
      data.pixels = readSurface(data);
    } catch {
      postMessage({generation, ack:data.id, needsPixelBuffer:true});
      return;
    }
  }
  const prior = history.at(-1), frame = makeFrame(data,prior);
  if (prior && prior.scene === frame.scene) {
    const visible = advance(tracks, prior,frame);
    const visibleIds = new Set(visible.map(track => track.id));
    dormant = dormant.filter(track => frame.time-track.lost < REACQUIRE_SECONDS);
    for (const track of tracks) {
      if (!visibleIds.has(track.id)) dormant.push({ ...track, lost: prior.time });
    }
    dormant = dormant.slice(-MAX_TRACKS);
    tracks = visible;
  } else {
    tracks = [];
    dormant = [];
    if (prior && prior.shot !== frame.shot) upcomingCars = [];
  }
  frame.cars = tracks.filter(track => track.label === "Car").map(({id, box, segment}) => ({id, box, segment}));
  history.push(frame);
  while (history.length > 1 && (frame.time-history[0].time > HISTORY_SECONDS || history.length > 80)) history.shift();
  send(data.id);
};
