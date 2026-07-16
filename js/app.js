// SynthIQ App Logic – Modal + Chatbot + Predictions

let currentType = null;
const pages = document.querySelectorAll('.page');

// ── Page Navigation ──
function showPage(id) {
  pages.forEach(p => { p.classList.remove('active'); });
  document.getElementById(id).classList.add('active');
}

// ── Authentication ──
document.getElementById('login-form').addEventListener('submit', (e) => {
  e.preventDefault();
  const role = document.getElementById('role-select').value;
  if(!role) return;
  // Could save user data here
  const btn = document.getElementById('btn-login');
  btn.innerHTML = `<span class="btn-bg"></span><span class="btn-content">Authenticating...</span>`;
  setTimeout(() => { showPage('page-hero'); }, 600);
});

// ── Buttons ──
document.getElementById('nav-logo').addEventListener('click', () => {
  if (!document.getElementById('page-login').classList.contains('active')) {
    hideResults();
    showPage('page-hero');
  }
});
document.getElementById('btn-start').addEventListener('click', () => showPage('page-select'));
document.getElementById('btn-back').addEventListener('click', () => { hideResults(); showPage('page-select'); });
document.getElementById('btn-new').addEventListener('click', () => { hideResults(); });
document.getElementById('card-organic').addEventListener('click', () => initType('organic'));
document.getElementById('card-inorganic').addEventListener('click', () => initType('inorganic'));

// ── How It Works Modal ──
const overlay = document.getElementById('modal-overlay');
document.getElementById('btn-learn').addEventListener('click', () => overlay.classList.add('open'));
document.getElementById('modal-close').addEventListener('click', () => overlay.classList.remove('open'));
document.getElementById('modal-start').addEventListener('click', () => { overlay.classList.remove('open'); showPage('page-select'); });
overlay.addEventListener('click', e => { if (e.target === overlay) overlay.classList.remove('open'); });

// ── Type Init ──
function initType(type) {
  currentType = type;
  const db = SYNTH_DATA[type];
  document.getElementById('pred-type-label').textContent = type === 'organic' ? 'Organic' : 'Inorganic';
  const s1 = document.getElementById('sel-r1'), s2 = document.getElementById('sel-r2');
  s1.innerHTML = '<option value="">— Choose Reactant 1 —</option>';
  s2.innerHTML = '<option value="">— Choose Reactant 2 —</option>';
  db.reactant1.forEach(r => { const o = document.createElement('option'); o.value = r; o.textContent = r; s1.appendChild(o); });
  db.reactant2.forEach(r => { const o = document.createElement('option'); o.value = r; o.textContent = r; s2.appendChild(o); });
  hideResults();
  showPage('page-predictor');
}

// ── Prediction ──
document.getElementById('btn-predict').addEventListener('click', async () => {
  const r1 = document.getElementById('sel-r1').value;
  const r2 = document.getElementById('sel-r2').value;
  if (!r1) shake(document.getElementById('sel-r1').parentElement);
  if (!r2) shake(document.getElementById('sel-r2').parentElement);
  if (!r1 || !r2 || r1 === r2) return;
  const btn = document.getElementById('btn-predict');
  const txt = document.getElementById('btn-predict-text');
  txt.innerHTML = 'Analysing&nbsp;<span class="dots"><span></span><span></span><span></span></span>';
  btn.classList.add('loading');
  await sleep(1300);
  const result = predict(currentType, r1, r2);
  txt.textContent = 'Run AI Prediction';
  btn.classList.remove('loading');
  renderResults(r1, r2, result);
});

function renderResults(r1, r2, res) {
  const s = document.getElementById('results-section');
  document.getElementById('eq-reactants').textContent = `${r1} + ${r2}`;
  document.getElementById('eq-product').textContent   = res.substrate || '—';
  document.getElementById('res-product').textContent  = res.substrate || '—';
  document.getElementById('res-ligand').textContent   = res.ligand || res.catalyst || '—';
  document.getElementById('res-solvent').textContent  = res.solvent || '—';
  document.getElementById('res-reagent').textContent  = res.reagent || '—';

  const tc = res.tempCat;
  document.getElementById('res-temp').textContent      = tc.label;
  document.getElementById('res-temp').style.color      = tc.color;
  document.getElementById('res-temp-icon').textContent = tc.icon;
  document.getElementById('temp-stripe').style.background = `linear-gradient(90deg,${tc.color},transparent)`;

  const pc = res.pressureCat;
  document.getElementById('res-pressure').textContent    = pc.label;
  document.getElementById('res-pressure').style.color    = pc.color;
  document.getElementById('res-pres-icon').textContent   = pc.icon;
  document.getElementById('pres-stripe').style.background = `linear-gradient(90deg,${pc.color},transparent)`;

  const phc = res.phCat;
  document.getElementById('res-ph').textContent       = phc.label;
  document.getElementById('res-ph').style.color       = phc.color;
  document.getElementById('res-ph-icon').textContent  = phc.icon;
  document.getElementById('ph-stripe').style.background = `linear-gradient(90deg,${phc.color},transparent)`;

  document.getElementById('res-yield').textContent = '0';
  s.classList.add('visible');
  setTimeout(() => {
    document.getElementById('conf-fill').style.width = res.confidence + '%';
    document.getElementById('conf-pct').textContent  = res.confidence + '%';
  }, 300);
  animateCounter('res-yield', 0, parseFloat(res.yield), 1400, 1);
  setTimeout(() => { document.getElementById('yield-fill').style.width = Math.min(res.yield, 100) + '%'; }, 400);
  setTimeout(() => { s.scrollIntoView({ behavior: 'smooth', block: 'start' }); }, 250);
}

function hideResults() { document.getElementById('results-section').classList.remove('visible'); }

// ── Chatbot ──
const CHATBOT_KB = [
  { keys: ['what is synthiq','about synthiq','synthiq'],        reply: '⚗️ <strong>SynthIQ</strong> is an AI-powered chemical reaction predictor trained on 6,000+ real organic and inorganic reactions using a <strong>Random Forest Classifier</strong> with ~80% accuracy.' },
  { keys: ['how accurate','accuracy','model'],                  reply: '🎯 The ML model achieves ~<strong>80% accuracy</strong>. It uses <strong>feature engineering</strong> to convert numerical outputs into human-readable categories: Low/Medium/High for temperature and pressure, and Acidic/Neutral/Basic for pH.' },
  { keys: ['how to use','how does it work','steps','guide'],    reply: '📋 <strong>3 simple steps:</strong><br>1️⃣ Click "Start Predicting"<br>2️⃣ Choose Organic or Inorganic<br>3️⃣ Pick Reactant 1 + Reactant 2<br>→ Get 8 instant predictions!' },
  { keys: ['organic','suzuki','coupling','aryl'],                reply: '🧬 <strong>Organic reactions</strong> use Suzuki cross-coupling — aryl halides react with boronic acids, catalyzed by <strong>Pd(OAc)₂</strong> with various phosphine ligands (P(tBu)₃, AmPhos, P(Ph)₃, etc.)' },
  { keys: ['inorganic','ionic','metal','halide'],                reply: '⚡ <strong>Inorganic reactions</strong> involve metal halide ionic exchanges (AgBr, FeI₂, MgBr₂, etc.) with Pt or Fe catalysts in aqueous or ethanolic media.' },
  { keys: ['output','predict','result','what do i get'],        reply: '📊 SynthIQ predicts <strong>8 outputs</strong>:<br>🧫 Product Substrate<br>🔗 Optimal Ligand<br>🧪 Solvent<br>🧬 Reagent<br>🌡️ Temperature (Low/Med/High)<br>🔬 Pressure (Low/Med/High)<br>⚗️ pH (Acidic/Neutral/Basic)<br>📈 Yield %' },
  { keys: ['temperature','temp','heat'],                         reply: '🌡️ Temperature is predicted as a <strong>feature-engineered category</strong>:<br>❄️ <strong>Low</strong> = below 80°C<br>🌡️ <strong>Medium</strong> = 80–100°C<br>🔥 <strong>High</strong> = above 100°C' },
  { keys: ['pressure','atm'],                                   reply: '🔬 Pressure is predicted as:<br>🟦 <strong>Low</strong> = below 2 atm<br>🔷 <strong>Medium</strong> = 2–4 atm<br>🔴 <strong>High</strong> = above 4 atm' },
  { keys: ['ph','acid','basic','neutral'],                       reply: '⚗️ pH is classified as:<br>🔴 <strong>Acidic</strong> = pH < 6.5<br>⚪ <strong>Neutral</strong> = pH 6.5–7.5<br>🟢 <strong>Basic</strong> = pH > 7.5' },
  { keys: ['yield','percent','efficiency'],                      reply: '📈 Yield predictions are always ≥80% as the model recommends <strong>optimal conditions</strong>. The actual yield depends on experimental factors.' },
  { keys: ['ligand','phosphine','catalyst'],                     reply: '🔗 Common ligands predicted include:<br>• P(tBu)₃ — bulky, great for oxidative addition<br>• AmPhos — air stable<br>• P(Ph)₃ — classic phosphine<br>• P(Cy)₃ — electron-rich<br>• P(o-Tol)₃ — steric control' },
  { keys: ['hello','hi','hey','greet'],                          reply: '👋 Hello! I\'m <strong>ChemBot</strong>! Ask me about SynthIQ, predictions, chemistry concepts, or how to use the tool. I\'m here to help! 🧪' },
  { keys: ['thank','thanks'],                                    reply: '🙌 You\'re welcome! Happy experimenting with SynthIQ! ⚗️' },
  { keys: ['dataset','data','excel'],                            reply: '📁 The ML models are trained on:<br>📗 <strong>Organic_dataset.xlsx</strong> — 5,760 Suzuki coupling reactions<br>📘 <strong>inorganic_dataset.xlsx</strong> — 564 ionic reactions' },
];

function getBotReply(msg) {
  const lower = msg.toLowerCase();
  for (const entry of CHATBOT_KB) {
    if (entry.keys.some(k => lower.includes(k))) return entry.reply;
  }
  return '🤔 Hmm, I\'m not sure about that. Try asking about <strong>how to predict reactions</strong>, <strong>organic vs inorganic</strong>, <strong>outputs</strong>, or <strong>model accuracy</strong>!';
}

const chatWindow  = document.getElementById('chatbot-window');
const chatToggle  = document.getElementById('chatbot-toggle');
const chatClose   = document.getElementById('chatbot-close');
const chatInput   = document.getElementById('chatbot-input');
const chatSend    = document.getElementById('chatbot-send');
const chatMsgs    = document.getElementById('chatbot-messages');
const chatBadge   = document.getElementById('chatbot-badge');

chatToggle.addEventListener('click', () => {
  chatWindow.classList.toggle('open');
  chatBadge.style.display = 'none';
});
chatClose.addEventListener('click', () => chatWindow.classList.remove('open'));

async function sendChat() {
  const msg = chatInput.value.trim();
  if (!msg) return;
  addMsg(msg, 'user');
  chatInput.value = '';
  const typing = addTyping();
  await sleep(900 + Math.random() * 400);
  typing.remove();
  addMsg(getBotReply(msg), 'bot');
}

chatSend.addEventListener('click', sendChat);
chatInput.addEventListener('keydown', e => { if (e.key === 'Enter') sendChat(); });

function addMsg(html, who) {
  const div = document.createElement('div');
  div.className = `chat-msg ${who}-msg`;
  const bubble = document.createElement('div');
  bubble.className = 'msg-bubble';
  bubble.innerHTML = html;
  div.appendChild(bubble);
  chatMsgs.appendChild(div);
  chatMsgs.scrollTop = chatMsgs.scrollHeight;
  return div;
}
function addTyping() {
  const div = document.createElement('div');
  div.className = 'chat-msg bot-msg';
  div.innerHTML = '<div class="typing-bubble"><div class="typing-dot"></div><div class="typing-dot"></div><div class="typing-dot"></div></div>';
  chatMsgs.appendChild(div);
  chatMsgs.scrollTop = chatMsgs.scrollHeight;
  return div;
}

// ── Ticker ──
const TICKER = ['AgBr + MgI₂ → AgI + MgBr₂','Pd(OAc)₂ · Suzuki Coupling','HI + NaOH → NaI + H₂O','P(tBu)₃ · AmPhos · Ligands','pH: Acidic / Neutral / Basic','Temp: Low / Medium / High','FeI₂ + CaI₂ · Ionic Exchange','Yield ≥ 80% · Optimised ML'];
const ticker = document.getElementById('ticker-inner');
if (ticker) {
  [...TICKER, ...TICKER].forEach(t => {
    const s = document.createElement('span'); s.className = 'ticker-item'; s.textContent = t;
    ticker.appendChild(s);
  });
}

// ── Utilities ──
function shake(el) {
  el.style.borderColor = 'rgba(239,68,68,.7)';
  const moves = ['-8px','8px','-5px','5px','0px'];
  moves.reduce((p,x) => p.then(() => new Promise(r => { el.style.transform = `translateX(${x})`; setTimeout(r, 60); })), Promise.resolve())
    .then(() => { el.style.transform = ''; setTimeout(() => el.style.borderColor = '', 700); });
}
function sleep(ms) { return new Promise(r => setTimeout(r, ms)); }
function animateCounter(id, from, to, dur, dec=2) {
  const el = document.getElementById(id), start = performance.now();
  const tick = now => { const t = Math.min((now-start)/dur,1), e = 1-Math.pow(1-t,3); el.textContent = (from+(to-from)*e).toFixed(dec); if(t<1) requestAnimationFrame(tick); else el.textContent = to.toFixed(dec); };
  requestAnimationFrame(tick);
}

// ── Background canvas ──
(function(){
  const c = document.getElementById('bg-canvas'), ctx = c.getContext('2d');
  let W, H, pts = [];
  function resize(){ W = c.width = window.innerWidth; H = c.height = window.innerHeight; }
  window.addEventListener('resize', resize); resize();
  for(let i=0;i<70;i++) pts.push({x:Math.random()*W,y:Math.random()*H,vx:(Math.random()-.5)*.4,vy:(Math.random()-.5)*.4,r:Math.random()*2+.5,a:Math.random()*.3+.05});
  function draw(){
    ctx.clearRect(0,0,W,H);
    for(let i=0;i<pts.length;i++) for(let j=i+1;j<pts.length;j++){
      const dx=pts[i].x-pts[j].x,dy=pts[i].y-pts[j].y,d=Math.sqrt(dx*dx+dy*dy);
      if(d<130){ctx.beginPath();ctx.moveTo(pts[i].x,pts[i].y);ctx.lineTo(pts[j].x,pts[j].y);ctx.strokeStyle=`rgba(0,212,255,${.05*(1-d/130)})`;ctx.lineWidth=.7;ctx.stroke();}
    }
    pts.forEach(p=>{ctx.beginPath();ctx.arc(p.x,p.y,p.r,0,Math.PI*2);ctx.fillStyle=`rgba(0,212,255,${p.a})`;ctx.fill();p.x+=p.vx;p.y+=p.vy;if(p.x<0||p.x>W)p.vx*=-1;if(p.y<0||p.y>H)p.vy*=-1;});
    requestAnimationFrame(draw);
  }
  draw();
})();

// ── Floating formulas ──
(function(){
  const F=['C₆H₁₂O₆','NaCl','H₂SO₄','Pd(OAc)₂','NH₃','CH₃OH','Fe₂O₃','P(tBu)₃','NaOH','ZnI₂','CaI₂','MeCN','EtOH','Ar-B(OH)₂','[Pd⁰]','ΔG','pH','Ksp','AgBr→AgI','Suzuki','KMnO₄','HCl','KOH'];
  const con = document.getElementById('formulas-container');
  F.forEach(f => {
    const el = document.createElement('div'); el.className = 'formula-float'; el.textContent = f;
    el.style.left = (3+Math.random()*94)+'%';
    el.style.animationDuration = (16+Math.random()*22)+'s';
    el.style.animationDelay = (-Math.random()*22)+'s';
    el.style.fontSize = (10+Math.random()*5)+'px';
    con.appendChild(el);
  });
})();
