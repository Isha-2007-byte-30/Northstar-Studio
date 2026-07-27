const navToggle = document.querySelector('.nav-toggle');
const navLinks = document.querySelector('.nav-links');
const yearEl = document.getElementById('year');

if (yearEl) {
  yearEl.textContent = new Date().getFullYear();
}

if (navToggle && navLinks) {
  navToggle.addEventListener('click', () => {
    navLinks.classList.toggle('open');
  });

  navLinks.querySelectorAll('a').forEach((link) => {
    link.addEventListener('click', () => navLinks.classList.remove('open'));
  });
}

function loadDashboardSummary() {
  const data = window.dashboardSummary;
  if (!data) {
    return;
  }

  document.getElementById('best-model').textContent = data.bestModel;
  document.getElementById('rmse').textContent = data.rmse;
  document.getElementById('mae').textContent = data.mae;
  document.getElementById('r2').textContent = data.r2;
  document.getElementById('insight').textContent = data.insight;

  const findingsList = document.getElementById('findings-list');
  if (findingsList) {
    findingsList.innerHTML = data.findings.map((item) => `<li>${item}</li>`).join('');
  }
}

loadDashboardSummary();
