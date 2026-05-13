const API = 'http://localhost:8000';

const el = (sel) => document.querySelector(sel);
const messages = el('#messages');
const query = el('#query');
const sendBtn = el('#sendBtn');
const ingestBtn = el('#ingestBtn');
const ingestStatus = el('#ingestStatus');

function addMessage(text, who='bot', sources=[]) {
  const div = document.createElement('div');
  div.className = `msg ${who}`;
  div.innerHTML = `<div>${text.replaceAll('\n', '<br>')}</div>`;
  if (sources.length) {
    const cites = sources.map(s => {
      const loc = s.location ? ` (${s.location})` : '';
      return `• <b>${s.source}</b>${loc} — score: ${s.score.toFixed(3)}`;
    }).join('<br>');
    const cdiv = document.createElement('div');
    cdiv.className = 'citations';
    cdiv.innerHTML = `<div><b>Citations:</b><br>${cites}</div>`;
    div.appendChild(cdiv);
  }
  messages.appendChild(div);
  messages.scrollTop = messages.scrollHeight;
}

sendBtn.onclick = async () => {
  const q = query.value.trim();
  if (!q) return;
  addMessage(q, 'user');
  query.value = '';
  addMessage('Thinking…');
  try {
    const res = await fetch(`${API}/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query: q })
    });
    const data = await res.json();
    messages.lastChild.remove();
    addMessage(data.answer, 'bot', data.sources || []);
  } catch (e) {
    messages.lastChild.remove();
    addMessage('Error: could not reach backend. Is FastAPI running?', 'bot');
  }
};

ingestBtn.onclick = async () => {
  ingestStatus.textContent = '… building';
  try {
    const res = await fetch(`${API}/ingest`, { method: 'POST' });
    const data = await res.json();
    ingestStatus.textContent = `Indexed ${data.chunks_indexed} chunks (dim ${data.dims})`;
  } catch (e) {
    ingestStatus.textContent = 'Error';
  }
};
