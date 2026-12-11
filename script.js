// GANTI URL INI dengan alamat Hugging Face Space Anda (tanpa garis miring di akhir)
const API_BASE_URL = "https://NAMAUSER-NAMASPACE.hf.space";

const PRESETS = {
  buzzer_ekstrem: {
    text: "RT @promo_bot: WIN FREE IPHONE 16 NOW!! Click link in bio immediately!! #giveaway #free #win #followback #f4f #rt",
    followers_count: 12,
    friends_count: 4990,
    statuses_count: 85000,
    account_age_days: 30,
    favourites_count: 0,
    listed_count: 0,
    verified: false,
  },
  portal_berita: {
    text: "BREAKING NEWS: Global markets rally today following central bank interest rate announcement. Read full report here.",
    followers_count: 450000,
    friends_count: 120,
    statuses_count: 320000,
    account_age_days: 2500,
    favourites_count: 15,
    listed_count: 3200,
    verified: true,
  },
  organik_normal: {
    text: "Just finished reading a great paper on machine learning interpretability. Really insightful discussion on feature attribution.",
    followers_count: 620,
    friends_count: 410,
    statuses_count: 2450,
    account_age_days: 1460,
    favourites_count: 1890,
    listed_count: 14,
    verified: false,
  },
};

// Cek status server Hugging Face otomatis saat halaman dibuka
async function checkServerHealth() {
  const pill = document.getElementById("api-status");
  const statusText = document.getElementById("api-status-text");

  try {
    const res = await fetch(`${API_BASE_URL}/health`);
    if (res.ok) {
      pill.className = "status-pill status-online";
      statusText.textContent = "Model API Online & Siap";
    } else {
      throw new Error("Server tidak merespons");
    }
  } catch (err) {
    pill.className = "status-pill status-offline";
    statusText.textContent = "Model API Sleep / Offline (Menunggu Bangun)";
  }
}

function applyPreset(key) {
  const data = PRESETS[key];
  if (!data) return;
  document.getElementById("text-input").value = data.text;
  document.getElementById("followers_count").value = data.followers_count;
  document.getElementById("friends_count").value = data.friends_count;
  document.getElementById("statuses_count").value = data.statuses_count;
  document.getElementById("account_age_days").value = data.account_age_days;
  document.getElementById("favourites_count").value = data.favourites_count;
  document.getElementById("listed_count").value = data.listed_count;
  document.getElementById("verified").checked = data.verified;
}

function resetForm() {
  document.getElementById("predict-form").reset();
  document.getElementById("result-section").classList.add("hidden");
}

document.getElementById("predict-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const submitBtn = document.getElementById("submit-btn");
  submitBtn.disabled = true;
  submitBtn.textContent = "Memproses Inferensi Model...";

  const payload = {
    text: document.getElementById("text-input").value,
    followers_count: parseInt(document.getElementById("followers_count").value, 10) || 0,
    friends_count: parseInt(document.getElementById("friends_count").value, 10) || 0,
    statuses_count: parseInt(document.getElementById("statuses_count").value, 10) || 0,
    account_age_days: parseInt(document.getElementById("account_age_days").value, 10) || 0,
    favourites_count: parseInt(document.getElementById("favourites_count").value, 10) || 0,
    listed_count: parseInt(document.getElementById("listed_count").value, 10) || 0,
    verified: document.getElementById("verified").checked,
  };

  try {
    const response = await fetch(`${API_BASE_URL}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    if (!response.ok) {
      throw new Error(`HTTP Error: ${response.status}`);
    }

    const result = await response.json();
    renderResult(result);
  } catch (error) {
    alert(
      "Gagal terhubung ke Backend Hugging Face. Pastikan Space berstatus 'Running' dan URL di script.js sudah benar.\nDetail: " +
        error.message
    );
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = "Jalankan Klasifikasi Hybrid Stacking Ensemble";
  }
});

function renderResult(data) {
  const resultSection = document.getElementById("result-section");
  const banner = document.getElementById("result-banner");
  const title = document.getElementById("result-title");
  const desc = document.getElementById("result-desc");

  resultSection.classList.remove("hidden");

  if (data.prediction === 1) {
    banner.className = "result-banner banner-buzzer";
    title.textContent = "TERDETEKSI AKUN BUZZER (KELAS 1)";
    desc.textContent =
      "Meta-Learner Level-1 mengklasifikasikan akun ini sebagai akun buzzer berdasarkan sintesis probabilitas teks dan rasio perilaku.";
  } else {
    banner.className = "result-banner banner-organic";
    title.textContent = "AKUN ORGANIK / NON-BUZZER (KELAS 0)";
    desc.textContent =
      "Meta-Learner Level-1 mengklasifikasikan akun ini sebagai pengguna organik dengan pola interaksi dan narasi alami.";
  }

  const pctBuzzer = (data.prob_buzzer * 100).toFixed(2);
  const pctOrganic = (data.prob_non_buzzer * 100).toFixed(2);

  document.getElementById("prob-buzzer-text").textContent = `${pctBuzzer}%`;
  document.getElementById("prob-buzzer-bar").style.width = `${pctBuzzer}%`;

  document.getElementById("prob-organic-text").textContent = `${pctOrganic}%`;
  document.getElementById("prob-organic-bar").style.width = `${pctOrganic}%`;

  // Render Level-0 Base Learners Breakdown
  const l0Grid = document.getElementById("level0-grid");
  l0Grid.innerHTML = "";
  if (data.level_0_breakdown) {
    Object.entries(data.level_0_breakdown).forEach(([name, probs]) => {
      const card = document.createElement("div");
      card.className = "l0-card";
      card.innerHTML = `
        <div class="l0-title">${name}</div>
        <div class="l0-stat">Prob. Buzzer: <strong>${(probs.prob_buzzer * 100).toFixed(2)}%</strong></div>
        <div class="l0-stat">Prob. Non-Buzzer: ${(probs.prob_non_buzzer * 100).toFixed(2)}%</div>
      `;
      l0Grid.appendChild(card);
    });
  }

  // Render Tabel 5 Fitur Perilaku
  const bf = data.behavior_features;
  const rows = [
    ["1", "followers_ratio", "followers_count / (friends_count + 1)", bf.followers_ratio.toFixed(4)],
    ["2", "tweet_freq", "statuses_count / (account_age_days + 1)", bf.tweet_freq.toFixed(4)],
    ["3", "fav_per_tweet", "favourites_count / (statuses_count + 1)", bf.fav_per_tweet.toFixed(4)],
    ["4", "listed_ratio", "listed_count / (followers_count + 1)", bf.listed_ratio.toFixed(4)],
    ["5", "verified_flag", "1 if verified else 0", bf.verified_flag.toFixed(4)],
  ];

  const tbody = document.getElementById("feature-table-body");
  tbody.innerHTML = rows
    .map(
      (r) =>
        `<tr><td>${r[0]}</td><td><code>${r[1]}</code></td><td>${r[2]}</td><td><strong>${r[3]}</strong></td></tr>`
    )
    .join("");

  document.getElementById("cleaned-text-output").textContent =
    data.cleaned_text || "(kosong setelah cleaning)";
}

window.addEventListener("DOMContentLoaded", checkServerHealth);