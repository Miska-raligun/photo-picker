// Layered dusk landscape drawn at the panel's aspect ratio, with a fixed
// focus point so the sun and reticle stay aligned through window resizes.
export function Rangefinder() {
  return (
    <svg className="rangefinder" viewBox="0 0 800 440" aria-hidden="true">
      <defs>
        <linearGradient id="sky" x2="0" y2="1">
          <stop stopColor="#345769"/><stop offset=".37" stopColor="#c18879"/>
          <stop offset=".63" stopColor="#ffc482"/><stop offset="1" stopColor="#594658"/>
        </linearGradient>
        <radialGradient id="glow">
          <stop stopColor="#ffdb93"/><stop offset="1" stopColor="#ff9c57" stopOpacity="0"/>
        </radialGradient>
        <path id="fir" d="M0 0l-4 14 2-1-5 12 4-2-7 14 5-2-9 16 12-3v9h4v-9l12 3-9-16 5 2-7-14 4 2-5-12 2 1Z"/>
        <filter id="grain"><feTurbulence baseFrequency=".55" numOctaves="3" stitchTiles="stitch"/></filter>
      </defs>
      <path fill="url(#sky)" d="M0 0h800v440H0z"/>
      <circle cx="506" cy="183" r="240" fill="url(#glow)"/>
      <circle cx="506" cy="183" r="47" fill="#ffedba"/>
      <path fill="#ffddb1" opacity=".45" d="M283 143l124-6 91 6zm249-49 119-6 88 6zm-12 97 75-4 47 4z"/>
      <path fill="#ae7162" d="M0 240L321 157l52 41 18-6 61 36 23-10 37 12 62-35 10 1 63-27 153 44v62H0Z"/>
      <path fill="#77555a" d="M0 267L251 130l32 9 37 39 21-5 79 58 85 30 36-13 48-42 16-1 63-61 14 6 49-32 69-48v205H0Z"/>
      <path fill="#424658" d="M0 269L203 169l55 22 50 1 31 26 82 21 50 30H0ZM519 269l91-36 62-48 19 3 109-83v164Z"/>
      <path fill="#253644" d="M0 277V126l207 61 65 40 44 9 49 21 63 20ZM556 277l112-44 51-49 81-26v119Z"/>
      <path stroke="#ffcd91" strokeWidth="2" d="M449 281h118m-87 5h51m-68 7h82m-54 6h32m-60 7h69m-45 8h44m-67 10h56m-50 9h75m-93 13h69"/>
      <path fill="#172b36" d="M0 302l207-21 108 31 67 21 48 51 160-53 57-48 153-39v196H0Z"/>
      <g fill="#101f29">
        {Array.from({length: 68}, (_, i) => {
          const x = 535 + i * 4;
          const y = 407 - i * 2.1;
          const scale = (i + 7) * (.013 + .028 * Math.abs(Math.sin(i * 13.7)));
          return <use key={i} href="#fir" transform={`translate(${x} ${y - scale * 55}) scale(${scale})`} />;
        })}
      </g>
      <path fill="#101f29" d="M0 440l508-51 292-144v195Z"/>
      <path filter="url(#grain)" opacity=".12" d="M0 0h800v440H0z"/>
      <path stroke="#fff" fill="none" opacity=".85" strokeWidth="2" d="M435 135v-19h19m104 0h19v19m0 96v19h-19m-104 0h-19v-19"/>
    </svg>
  );
}
