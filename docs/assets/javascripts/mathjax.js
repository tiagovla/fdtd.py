window.MathJax = {
  tex: {
    tags: "ams",
    inlineMath: [["\\(", "\\)"]],
    displayMath: [["\\[", "\\]"]],
    processEscapes: true,
    processEnvironments: true,
  },
  options: {
    ignoreHtmlClass: "tex2jax_ignore",
    processHtmlClass: "arithmatex",
  },
};

document$.subscribe(() => {
  window.MathJax?.typesetPromise();
});
