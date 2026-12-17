'use strict';

// Every available sentence/voice pair occurs once. In a four-speaker round
// each speaker has one take with the newer voice at A and one at B.
function trialDeck(choices, shuffle, coin) {
  const speakers = shuffle([...new Set(choices.map(row => row.sp))]);
  const prompts = shuffle([...new Set(choices.map(row => row.row))]);
  const indices = new Map(prompts.map(row => [row, new Map()]));
  choices.forEach(({row, sp}, i) => indices.get(row).set(sp, i));
  const order = [], reverse = [];
  const pairs = Math.floor(prompts.length / 2);
  const entries = [];
  function add(row, sp, flip) {
    entries.push([indices.get(row).get(sp), flip]);
    if (entries.length === 8) flush();
  }
  function flush() {
    for (const [index, flip] of shuffle(entries.splice(0))) {
      order.push(index);
      reverse.push(flip);
    }
  }
  for (let k = 0; k < pairs; k++) {
    speakers.forEach((sp, j) => {
      const start = 2 * ((k + j) % pairs);
      const flip = coin();
      add(prompts[start], sp, flip);
      add(prompts[start + 1], sp, 1 - flip);
    });
  }
  if (prompts.length % 2) speakers.forEach(sp => add(prompts.at(-1), sp, coin()));
  flush();
  return {order, reverse, index:0, votes:{}};
}

function validSession(old, n) {
  const valid = i => Number.isInteger(i) && i >= 0 && i < n;
  return !!old && Array.isArray(old.order) && old.order.length === n &&
    new Set(old.order).size === n && old.order.every(valid) &&
    Array.isArray(old.reverse) && old.reverse.length === n &&
    old.reverse.every(x => x === 0 || x === 1) && valid(old.index) &&
    old.votes && typeof old.votes === 'object' && !Array.isArray(old.votes) &&
    Object.entries(old.votes).every(([k,v]) =>
      String(+k) === k && valid(+k) && ['A','B','tie','skip'].includes(v));
}

function block(session, index = session.index) {
  const start = index - index % 8, end = Math.min(start + 8, session.order.length);
  let done = 0;
  for (let i = start; i < end; i++) if (session.votes[i]) done++;
  return {start, end, done, size:end - start, complete:done === end - start};
}

function nextCase(session) {
  const n = session.order.length;
  for (let i = 1; i < n; i++) {
    const target = (session.index + i) % n;
    if (!session.votes[target]) return target;
  }
  return (session.index + 1) % n;
}

function volumeFor(item, tracks) {
  if (!tracks.length || tracks.some(r => !(Number.isFinite(r.level) && r.level > 0))) return 1;
  const floor = Math.min(...tracks.map(r => r.level));
  return Math.min(1, floor / item.level);
}
