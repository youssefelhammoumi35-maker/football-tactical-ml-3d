interface BrandLogoProps {
  size?: number;
}

/**
 * Logo vectoriel YYI-Tactical Fit :
 * Blason tactique (lignes de terrain + triangle de passes & nœuds ML)
 * accompagné du monogramme YYI.
 */
export function BrandLogo({ size = 40 }: BrandLogoProps) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 64 64"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      style={{ flexShrink: 0, display: "block" }}
      aria-hidden="true"
    >
      <defs>
        <linearGradient id="yyiShieldGrad" x1="6" y1="4" x2="58" y2="60" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#1e3a8a" />
          <stop offset="100%" stopColor="#0b1836" />
        </linearGradient>
        <linearGradient id="yyiNetGrad" x1="18" y1="36" x2="46" y2="16" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#34d399" />
          <stop offset="100%" stopColor="#fbbf24" />
        </linearGradient>
      </defs>
      <path
        d="M32 3L55 11.5V31.5C55 45.8 45.2 55.6 32 61C18.8 55.6 9 45.8 9 31.5V11.5L32 3Z"
        fill="url(#yyiShieldGrad)"
        stroke="#60a5fa"
        strokeOpacity="0.5"
        strokeWidth="1.8"
      />
      <line x1="13" y1="26" x2="51" y2="26" stroke="#ffffff" strokeOpacity="0.2" strokeWidth="1.2" />
      <circle cx="32" cy="26" r="7.5" stroke="#ffffff" strokeOpacity="0.24" strokeWidth="1.2" />
      <path
        d="M20 35L32 21L44 16L38 33Z"
        fill="#10b981"
        fillOpacity="0.18"
        stroke="url(#yyiNetGrad)"
        strokeWidth="1.9"
        strokeLinejoin="round"
      />
      <line x1="20" y1="35" x2="32" y2="21" stroke="#34d399" strokeWidth="2" strokeLinecap="round" />
      <line x1="32" y1="21" x2="44" y2="16" stroke="#fbbf24" strokeWidth="2" strokeLinecap="round" />
      <circle cx="20" cy="35" r="3.2" fill="#60a5fa" stroke="#ffffff" strokeWidth="1.3" />
      <circle cx="38" cy="33" r="2.8" fill="#34d399" stroke="#ffffff" strokeWidth="1.2" />
      <circle cx="32" cy="21" r="3.4" fill="#10b981" stroke="#ffffff" strokeWidth="1.4" />
      <circle cx="44" cy="16" r="3.8" fill="#f59e0b" stroke="#ffffff" strokeWidth="1.5" />
      <line x1="16" y1="40.5" x2="48" y2="40.5" stroke="#60a5fa" strokeOpacity="0.35" strokeWidth="1" />
      <text
        x="32"
        y="51.5"
        textAnchor="middle"
        fill="#ffffff"
        fontFamily="Inter Variable, Inter, Segoe UI, Arial, sans-serif"
        fontSize="11.5"
        fontWeight="800"
        letterSpacing="1.4"
      >
        YYI
      </text>
    </svg>
  );
}
