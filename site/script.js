/* ============================================================
   FicaMais — Scripts de Interação
   Entrada de seção, KPI contando, gráficos desenhando,
   hover com resposta, respeita prefers-reduced-motion
   ============================================================ */

(function() {
  'use strict';

  // ============================================================
  // Utilitários
  // ============================================================

  const prefersReducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  function easeOutCubic(t) { return 1 - Math.pow(1 - t, 3); }
  function easeOutQuart(t) { return 1 - Math.pow(1 - t, 4); }
  function easeOutExpo(t) { return t === 1 ? 1 : 1 - Math.pow(2, -10 * t); }

  function animateValue(el, start, end, duration, formatter) {
    if (prefersReducedMotion) {
      el.textContent = formatter(end);
      return;
    }
    const startTime = performance.now();
    function tick(now) {
      const progress = Math.min((now - startTime) / duration, 1);
      const eased = easeOutQuart(progress);
      const current = start + (end - start) * eased;
      el.textContent = formatter(current);
      if (progress < 1) requestAnimationFrame(tick);
    }
    requestAnimationFrame(tick);
  }

  function formatNumber(num) {
    if (num >= 1000) {
      return num.toLocaleString('pt-BR', { minimumFractionDigits: 0, maximumFractionDigits: 0 });
    }
    if (num % 1 !== 0) {
      return num.toLocaleString('pt-BR', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
    }
    return num.toLocaleString('pt-BR');
  }

  // ============================================================
  // Scroll Reveal com IntersectionObserver
  // ============================================================

  function initScrollReveal() {
    if (prefersReducedMotion) {
      document.querySelectorAll('.reveal').forEach(el => el.classList.add('visible'));
      return;
    }

    const observer = new IntersectionObserver((entries) => {
      entries.forEach(entry => {
        if (entry.isIntersecting) {
          entry.target.classList.add('visible');
          observer.unobserve(entry.target);
        }
      });
    }, { threshold: 0.12, rootMargin: '0px 0px -60px 0px' });

    document.querySelectorAll('.reveal').forEach(el => observer.observe(el));
  }

  // ============================================================
  // KPI Counter Animation
  // ============================================================

  function initKPICounter() {
    const kpis = document.querySelectorAll('.kpi-value[data-count]');
    if (!kpis.length) return;

    if (prefersReducedMotion) {
      kpis.forEach(el => {
        const target = parseFloat(el.dataset.count);
        el.textContent = formatNumber(target);
      });
      return;
    }

    const observer = new IntersectionObserver((entries) => {
      entries.forEach(entry => {
        if (entry.isIntersecting) {
          const el = entry.target;
          const target = parseFloat(el.dataset.count);
          animateValue(el, 0, target, 1600, formatNumber);
          observer.unobserve(el);
        }
      });
    }, { threshold: 0.5 });

    kpis.forEach(el => observer.observe(el));
  }

  // ============================================================
  // Kaplan-Meier Chart — desenha ao rolar
  // ============================================================

  function initKMChart() {
    const canvas = document.getElementById('km-chart');
    if (!canvas) return;

    const ctx = canvas.getContext('2d');

    // Dados reais do artefato Fase 1
    const data = {
      dias: [0, 30, 90, 180, 365],
      sobrevivencia: [100, 98.43, 97.83, 97.21, 96.15],
      recompra: [0, 1.57, 2.17, 2.79, 3.85]
    };

    function getCSSVars() {
      const style = getComputedStyle(document.documentElement);
      return {
        accent: style.getPropertyValue('--cor-destaque').trim(),
        grid: style.getPropertyValue('--cor-borda').trim(),
        text: style.getPropertyValue('--cor-texto-secundario').trim(),
        textPrimary: style.getPropertyValue('--cor-texto-primario').trim(),
      };
    }

    function drawChart(progress = 1) {
      const rect = canvas.getBoundingClientRect();
      const width = rect.width;
      const height = rect.height;
      const dpr = window.devicePixelRatio || 1;

      canvas.width = width * dpr;
      canvas.height = height * dpr;
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, width, height);

      const vars = getCSSVars();
      const padding = { top: 28, right: 28, bottom: 48, left: 64 };
      const plotW = width - padding.left - padding.right;
      const plotH = height - padding.top - padding.bottom;
      const maxY = 5; // escala 0-5% para recompra acumulada

      // Grade horizontal
      ctx.strokeStyle = vars.grid;
      ctx.lineWidth = 1;
      for (let i = 0; i <= 4; i++) {
        const y = padding.top + (plotH / 4) * i;
        ctx.beginPath();
        ctx.moveTo(padding.left, y);
        ctx.lineTo(padding.left + plotW, y);
        ctx.stroke();
      }

      // Grade vertical
      for (let i = 0; i < data.dias.length; i++) {
        const x = padding.left + (plotW / (data.dias.length - 1)) * i;
        ctx.beginPath();
        ctx.moveTo(x, padding.top);
        ctx.lineTo(x, padding.top + plotH);
        ctx.stroke();
      }

      // Linha da curva (step function Kaplan-Meier) - animada
      ctx.strokeStyle = vars.accent;
      ctx.lineWidth = 3.5;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';

      ctx.beginPath();
      const visiblePoints = prefersReducedMotion ? data.dias.length : Math.max(1, Math.ceil(data.dias.length * progress));
      for (let i = 0; i < visiblePoints; i++) {
        const x = padding.left + (plotW / (data.dias.length - 1)) * i;
        const y = padding.top + plotH - (data.recompra[i] / maxY) * plotH;
        if (i === 0) ctx.moveTo(x, y);
        else {
          const prevX = padding.left + (plotW / (data.dias.length - 1)) * (i - 1);
          const prevY = padding.top + plotH - (data.recompra[i - 1] / maxY) * plotH;
          ctx.lineTo(x, prevY);
          ctx.lineTo(x, y);
        }
      }
      ctx.stroke();

      // Pontos visíveis
      ctx.fillStyle = vars.accent;
      for (let i = 0; i < visiblePoints; i++) {
        const x = padding.left + (plotW / (data.dias.length - 1)) * i;
        const y = padding.top + plotH - (data.recompra[i] / maxY) * plotH;
        ctx.beginPath();
        ctx.arc(x, y, 6, 0, Math.PI * 2);
        ctx.fill();
      }

      // Rótulos (aparecem no final da animação)
      if (progress === 1) {
        ctx.fillStyle = vars.text;
        ctx.font = '13px Inter, system-ui, sans-serif';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'top';
        data.dias.forEach((dia, i) => {
          const x = padding.left + (plotW / (data.dias.length - 1)) * i;
          const label = i === 0 ? 'Início' : `${dia}d`;
          ctx.fillText(label, x, padding.top + plotH + 10);
        });

        ctx.textAlign = 'right';
        ctx.textBaseline = 'middle';
        for (let i = 0; i <= 4; i++) {
          const y = padding.top + (plotH / 4) * i;
          const val = (maxY - i * 1.25).toFixed(1);
          ctx.fillText(`${val}%`, padding.left - 12, y);
        }

        // Título eixo Y
        ctx.save();
        ctx.translate(18, height / 2);
        ctx.rotate(-Math.PI / 2);
        ctx.textAlign = 'center';
        ctx.font = '13px Inter, system-ui, sans-serif';
        ctx.fillText('Recompra acumulada (%)', 0, 0);
        ctx.restore();
      }
    }

    // Animação de desenho
    function animateChart() {
      if (prefersReducedMotion) {
        drawChart();
        return;
      }

      let progress = 0;
      const duration = 1400;
      const startTime = performance.now();

      function drawFrame(now) {
        progress = Math.min((now - startTime) / duration, 1);
        const eased = easeOutExpo(progress);
        drawChart(eased);
        if (progress < 1) requestAnimationFrame(drawFrame);
      }

      requestAnimationFrame(drawFrame);
    }

    // Observer para animar quando visível
    if (prefersReducedMotion) {
      drawChart();
    } else {
      const observer = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
          if (entry.isIntersecting) {
            animateChart();
            observer.unobserve(entry.target);
          }
        });
      }, { threshold: 0.25 });
      observer.observe(canvas);
    }

    // Redraw no resize
    let resizeTimeout;
    window.addEventListener('resize', () => {
      clearTimeout(resizeTimeout);
      resizeTimeout = setTimeout(() => {
        if (prefersReducedMotion) drawChart();
        else animateChart();
      }, 150);
    });

    // Redraw em mudança de tema
    window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => {
      if (prefersReducedMotion) drawChart();
      else animateChart();
    });
  }

  // ============================================================
  // Barras animadas para Incentivo (lucro negativo / uplift)
  // ============================================================

  function initIncentivoBars() {
    const tables = document.querySelectorAll('.incentivo-table');
    if (!tables.length) return;

    if (prefersReducedMotion) return; // CSS já mostra tudo

    const observer = new IntersectionObserver((entries) => {
      entries.forEach(entry => {
        if (entry.isIntersecting) {
          animateTableRows(entry.target);
          observer.unobserve(entry.target);
        }
      });
    }, { threshold: 0.3 });

    tables.forEach(table => observer.observe(table));
  }

  function animateTableRows(table) {
    const rows = table.querySelectorAll('tbody tr');
    rows.forEach((row, i) => {
      row.style.opacity = '0';
      row.style.transform = 'translateX(-20px)';
      row.style.transition = `opacity 0.4s ease ${i * 80}ms, transform 0.4s ease ${i * 80}ms`;
      requestAnimationFrame(() => {
        row.style.opacity = '1';
        row.style.transform = 'translateX(0)';
      });
    });
  }

  // ============================================================
  // Hover effects nos cards
  // ============================================================

  function initCardHover() {
    if (prefersReducedMotion) return;

    const cards = document.querySelectorAll('.problema-card, .modelo-card, .valor-card, .sql-card');
    cards.forEach(card => {
      card.addEventListener('mouseenter', () => {
        card.style.transition = 'border-color 0.2s ease, box-shadow 0.2s ease, transform 0.2s ease';
      });
      card.addEventListener('mouseleave', () => {
        card.style.transition = 'border-color 0.3s ease, box-shadow 0.3s ease, transform 0.3s ease';
      });
    });
  }

  // ============================================================
  // Smooth Scroll para links internos
  // ============================================================

  function initSmoothScroll() {
    document.querySelectorAll('a[data-scroll], a[href^="#"]').forEach(link => {
      link.addEventListener('click', (e) => {
        const href = link.getAttribute('href');
        if (!href || href === '#') return;
        const target = document.querySelector(href);
        if (target) {
          e.preventDefault();
          const headerHeight = document.querySelector('.site-header').offsetHeight;
          const targetPos = target.getBoundingClientRect().top + window.scrollY - headerHeight;
          if (prefersReducedMotion) {
            window.scrollTo(0, targetPos);
          } else {
            window.scrollTo({ top: targetPos, behavior: 'smooth' });
          }
          target.focus({ preventScroll: true });
        }
      });
    });
  }

  // ============================================================
  // Parallax sutil no hero background
  // ============================================================

  function initHeroParallax() {
    if (prefersReducedMotion) return;

    const heroBg = document.querySelector('.hero-bg');
    if (!heroBg) return;

    let ticking = false;
    function onScroll() {
      if (!ticking) {
        window.requestAnimationFrame(() => {
          const scrolled = window.scrollY;
          const hero = document.querySelector('.hero');
          if (hero) {
            const heroHeight = hero.offsetHeight;
            const progress = Math.min(scrolled / heroHeight, 1);
            heroBg.style.transform = `translateY(${scrolled * 0.15}px) scale(${1 + progress * 0.05})`;
            heroBg.style.opacity = 1 - progress * 0.3;
          }
          ticking = false;
        });
        ticking = true;
      }
    }

    window.addEventListener('scroll', onScroll, { passive: true });
  }

  // ============================================================
  // Inicialização
  // ============================================================

  function init() {
    initScrollReveal();
    initKPICounter();
    initKMChart();
    initIncentivoBars();
    initCardHover();
    initSmoothScroll();
    initHeroParallax();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }

})();