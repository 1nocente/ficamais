/* ============================================================
   FicaMais — Scripts de Interação
   Entrada de seção, KPI contando, gráfico desenhando
   Respeita prefers-reduced-motion
   ============================================================ */

(function() {
  'use strict';

  // ============================================================
  // Utilitários
  // ============================================================

  const prefersReducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  function easeOutCubic(t) { return 1 - Math.pow(1 - t, 3); }
  function easeOutQuart(t) { return 1 - Math.pow(1 - t, 4); }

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
    }, { threshold: 0.1, rootMargin: '0px 0px -50px 0px' });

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
          animateValue(el, 0, target, 1800, formatNumber);
          observer.unobserve(el);
        }
      });
    }, { threshold: 0.5 });

    kpis.forEach(el => observer.observe(el));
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
  // Kaplan-Meier Chart
  // ============================================================

  function initKMChart() {
    const canvas = document.getElementById('km-chart');
    if (!canvas) return;

    const ctx = canvas.getContext('2d');
    const dpr = window.devicePixelRatio || 1;

    // Dados reais do artefato Fase 1
    const data = {
      dias: [0, 30, 90, 180, 365],
      sobrevivencia: [100, 98.43, 97.83, 97.21, 96.15],
      // Recompra acumulada = 100 - sobrevivencia
      recompra: [0, 1.57, 2.17, 2.79, 3.85]
    };

    function drawChart() {
      const rect = canvas.getBoundingClientRect();
      const width = rect.width;
      const height = rect.height;

      canvas.width = width * dpr;
      canvas.height = height * dpr;
      ctx.scale(dpr, dpr);

      // Limpar
      ctx.clearRect(0, 0, width, height);

      const padding = { top: 24, right: 24, bottom: 40, left: 56 };
      const plotW = width - padding.left - padding.right;
      const plotH = height - padding.top - padding.bottom;

      // Eixos
      ctx.strokeStyle = getComputedStyle(document.documentElement).getPropertyValue('--cor-borda').trim();
      ctx.lineWidth = 1;

      // Grade horizontal (4 linhas)
      for (let i = 0; i <= 4; i++) {
        const y = padding.top + (plotH / 4) * i;
        ctx.beginPath();
        ctx.moveTo(padding.left, y);
        ctx.lineTo(padding.left + plotW, y);
        ctx.stroke();
      }

      // Grade vertical (5 pontos)
      for (let i = 0; i < data.dias.length; i++) {
        const x = padding.left + (plotW / (data.dias.length - 1)) * i;
        ctx.beginPath();
        ctx.moveTo(x, padding.top);
        ctx.lineTo(x, padding.top + plotH);
        ctx.stroke();
      }

      // Linha da curva (step function para Kaplan-Meier)
      const accentColor = getComputedStyle(document.documentElement).getPropertyValue('--cor-destaque').trim();
      ctx.strokeStyle = accentColor;
      ctx.lineWidth = 3;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';

      ctx.beginPath();
      data.dias.forEach((dia, i) => {
        const x = padding.left + (plotW / (data.dias.length - 1)) * i;
        const y = padding.top + plotH - (data.recompra[i] / 5) * plotH; // escala 0-5%
        if (i === 0) ctx.moveTo(x, y);
        else {
          // Step: linha horizontal do ponto anterior
          const prevX = padding.left + (plotW / (data.dias.length - 1)) * (i - 1);
          ctx.lineTo(x, padding.top + plotH - (data.recompra[i - 1] / 5) * plotH);
          ctx.lineTo(x, y);
        }
      });
      ctx.stroke();

      // Pontos
      ctx.fillStyle = accentColor;
      data.dias.forEach((dia, i) => {
        const x = padding.left + (plotW / (data.dias.length - 1)) * i;
        const y = padding.top + plotH - (data.recompra[i] / 5) * plotH;
        ctx.beginPath();
        ctx.arc(x, y, 5, 0, Math.PI * 2);
        ctx.fill();
      });

      // Rótulos eixo X
      ctx.fillStyle = getComputedStyle(document.documentElement).getPropertyValue('--cor-texto-secundario').trim();
      ctx.font = '12px Inter, system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      data.dias.forEach((dia, i) => {
        const x = padding.left + (plotW / (data.dias.length - 1)) * i;
        const label = i === 0 ? 'Início' : `${dia}d`;
        ctx.fillText(label, x, padding.top + plotH + 8);
      });

      // Rótulos eixo Y
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      for (let i = 0; i <= 4; i++) {
        const y = padding.top + (plotH / 4) * i;
        const val = (5 - i * 1.25).toFixed(1);
        ctx.fillText(`${val}%`, padding.left - 10, y);
      }

      // Título do eixo Y
      ctx.save();
      ctx.translate(16, height / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.textAlign = 'center';
      ctx.fillText('Recompra acumulada (%)', 0, 0);
      ctx.restore();
    }

    // Animação de desenho da linha
    function animateChart() {
      if (prefersReducedMotion) {
        drawChart();
        return;
      }

      const rect = canvas.getBoundingClientRect();
      const width = rect.width;
      const height = rect.height;
      const padding = { top: 24, right: 24, bottom: 40, left: 56 };
      const plotW = width - padding.left - padding.right;
      const plotH = height - padding.top - padding.bottom;

      const accentColor = getComputedStyle(document.documentElement).getPropertyValue('--cor-destaque').trim();
      const gridColor = getComputedStyle(document.documentElement).getPropertyValue('--cor-borda').trim();
      const textColor = getComputedStyle(document.documentElement).getPropertyValue('--cor-texto-secundario').trim();

      let progress = 0;
      const duration = 1500;
      const startTime = performance.now();

      function drawFrame(now) {
        progress = Math.min((now - startTime) / duration, 1);
        const eased = easeOutCubic(progress);

        const dpr = window.devicePixelRatio || 1;
        canvas.width = width * dpr;
        canvas.height = height * dpr;
        ctx.scale(dpr, dpr);
        ctx.clearRect(0, 0, width, height);

        // Grade (sempre visível)
        ctx.strokeStyle = gridColor;
        ctx.lineWidth = 1;
        for (let i = 0; i <= 4; i++) {
          const y = padding.top + (plotH / 4) * i;
          ctx.beginPath();
          ctx.moveTo(padding.left, y);
          ctx.lineTo(padding.left + plotW, y);
          ctx.stroke();
        }
        for (let i = 0; i < data.dias.length; i++) {
          const x = padding.left + (plotW / (data.dias.length - 1)) * i;
          ctx.beginPath();
          ctx.moveTo(x, padding.top);
          ctx.lineTo(x, padding.top + plotH);
          ctx.stroke();
        }

        // Linha animada
        ctx.strokeStyle = accentColor;
        ctx.lineWidth = 3;
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';
        ctx.beginPath();

        const visiblePoints = Math.max(1, Math.ceil(data.dias.length * eased));
        for (let i = 0; i < visiblePoints; i++) {
          const x = padding.left + (plotW / (data.dias.length - 1)) * i;
          const y = padding.top + plotH - (data.recompra[i] / 5) * plotH;
          if (i === 0) ctx.moveTo(x, y);
          else {
            const prevX = padding.left + (plotW / (data.dias.length - 1)) * (i - 1);
            const prevY = padding.top + plotH - (data.recompra[i - 1] / 5) * plotH;
            ctx.lineTo(x, prevY);
            ctx.lineTo(x, y);
          }
        }
        ctx.stroke();

        // Pontos visíveis
        ctx.fillStyle = accentColor;
        for (let i = 0; i < visiblePoints; i++) {
          const x = padding.left + (plotW / (data.dias.length - 1)) * i;
          const y = padding.top + plotH - (data.recompra[i] / 5) * plotH;
          ctx.beginPath();
          ctx.arc(x, y, 5, 0, Math.PI * 2);
          ctx.fill();
        }

        // Rótulos (aparecem no final)
        if (progress === 1) {
          ctx.fillStyle = textColor;
          ctx.font = '12px Inter, system-ui, sans-serif';
          ctx.textAlign = 'center';
          ctx.textBaseline = 'top';
          data.dias.forEach((dia, i) => {
            const x = padding.left + (plotW / (data.dias.length - 1)) * i;
            const label = i === 0 ? 'Início' : `${dia}d`;
            ctx.fillText(label, x, padding.top + plotH + 8);
          });
          ctx.textAlign = 'right';
          ctx.textBaseline = 'middle';
          for (let i = 0; i <= 4; i++) {
            const y = padding.top + (plotH / 4) * i;
            const val = (5 - i * 1.25).toFixed(1);
            ctx.fillText(`${val}%`, padding.left - 10, y);
          }
          ctx.save();
          ctx.translate(16, height / 2);
          ctx.rotate(-Math.PI / 2);
          ctx.textAlign = 'center';
          ctx.fillText('Recompra acumulada (%)', 0, 0);
          ctx.restore();
        }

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
      }, { threshold: 0.3 });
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
  // Inicialização
  // ============================================================

  function init() {
    initScrollReveal();
    initKPICounter();
    initKMChart();
    initSmoothScroll();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }

  // Re-inicializar gráfico em mudança de tema
  window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => {
    const canvas = document.getElementById('km-chart');
    if (canvas) {
      if (prefersReducedMotion) {
        // redraw simple
        const ctx = canvas.getContext('2d');
        const rect = canvas.getBoundingClientRect();
        const dpr = window.devicePixelRatio || 1;
        canvas.width = rect.width * dpr;
        canvas.height = rect.height * dpr;
        ctx.scale(dpr, dpr);
        // redraw chamaria initKMChart mas vamos só redesenhar
        // Para simplificar, recarrega a página ou chama drawChart
        // Aqui apenas forçamos redraw
        initKMChart();
      } else {
        initKMChart();
      }
    }
  });

})();