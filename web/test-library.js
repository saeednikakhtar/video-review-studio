"use strict";

(() => {
  const list = document.getElementById("library-list");
  const search = document.getElementById("clip-search");
  const fileInput = document.getElementById("live-file");
  const empty = document.getElementById("library-empty");
  const count = document.getElementById("library-count");
  let buttons = [], selected;

  function playEntry(autoplay = true) {
    if (!selected) return;
    const {clip, poster} = selected;
    const url = (clip.folder || "/library/") + encodeURIComponent(clip.file) + "?playback=buffered";
    fileInput.value = "";
    openVideo(url,clip.title,poster,autoplay);
  }

  function filter() {
    const query = search.value.toLowerCase().trim();
    let visible = 0;
    for (const button of buttons) {
      button.hidden = !button.textContent.toLowerCase().includes(query);
      if (!button.hidden) visible++;
    }
    count.textContent = query ? visible + " / " + buttons.length : buttons.length + " clips";
    empty.hidden = visible > 0;
  }
  function select(button) {
    for (const other of buttons) other.setAttribute("aria-pressed", String(other === button));
  }
  function render(entries) {
    buttons = entries.map((clip,index) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "shelf-clip";
      button.setAttribute("aria-pressed", "false");
      const picture = document.createElement("img");
      picture.src = "/library/posters/" + encodeURIComponent(clip.file.replace(/\.[^.]+$/, ".jpg"));
      picture.alt = "";
      picture.loading = index < 8 ? "eager" : "lazy";
      const words = document.createElement("span");
      const name = document.createElement("strong");
      const group = document.createElement("small");
      name.textContent = clip.title;
      group.textContent = clip.group;
      words.append(name,group);
      button.append(picture,words);
      button.addEventListener("click", () => {
        select(button);
        selected = {clip, poster:picture.src};
        playEntry();
      });
      return button;
    });
    list.replaceChildren(...buttons);
    filter();
    if (entries.length && !fileInput.files.length && !selected) {
      const initial = Math.max(0,entries.findIndex(clip => clip.file === "quad-outdoors-close.mp4"));
      select(buttons[initial]);
      selected = {clip:entries[initial],poster:buttons[initial].querySelector("img").src};
      playEntry(false);
    }
  }
  search.addEventListener("input", filter);
  fileInput.addEventListener("change", () => {
    if (!fileInput.files.length) return;
    selected = null;
    select(null);
  });
  fetch("/library/index.json").then(response => {
    if (!response.ok) throw new Error();
    return response.json();
  }).then(render).catch(() => {
    render([]);
    message("The video library could not be loaded. Reload to try again, or upload a file.");
  });
})();
