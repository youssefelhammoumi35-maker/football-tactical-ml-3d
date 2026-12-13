import { useEffect, useRef } from "react";
import Plotly, { type Config, type Data, type Layout } from "plotly.js-dist-min";
import { useTheme } from "@/context/ThemeContext";

export interface PlotlyChartProps {
  data: Record<string, unknown>[];
  layout?: Record<string, unknown>;
  config?: Record<string, unknown>;
  height?: number;
  onPointClick?: (customdata: unknown) => void;
}

export function PlotlyChart({
  data,
  layout = {},
  config = {},
  height = 360,
  onPointClick,
}: PlotlyChartProps) {
  const ref = useRef<HTMLDivElement | null>(null);
  const { palette } = useTheme();

  useEffect(() => {
    const el = ref.current;
    if (!el) return;

    const mergedLayout = {
      paper_bgcolor: palette.paper,
      plot_bgcolor: palette.plot,
      font: { family: "Inter Variable, Inter, sans-serif", color: palette.text, size: 11.5 },
      margin: { t: 32, r: 20, b: 44, l: 50 },
      xaxis: { gridcolor: palette.grid, zerolinecolor: palette.zero },
      yaxis: { gridcolor: palette.grid, zerolinecolor: palette.zero },
      ...layout,
    };

    const mergedConfig: Partial<Config> = {
      responsive: true,
      displaylogo: false,
      modeBarButtonsToRemove: ["lasso2d", "select2d"],
      ...(config as Partial<Config>),
    };

    Plotly.react(el, data as unknown as Data[], mergedLayout as Partial<Layout>, mergedConfig);

    const handleClick = (ev: { points?: Array<{ customdata?: unknown }> }) => {
      const cd = ev.points?.[0]?.customdata;
      if (cd !== undefined && onPointClick) onPointClick(cd);
    };

    const pEl = el as unknown as {
      on?: (e: string, fn: typeof handleClick) => void;
      removeAllListeners?: (e: string) => void;
    };
    pEl.removeAllListeners?.("plotly_click");
    if (onPointClick && pEl.on) {
      pEl.on("plotly_click", handleClick);
    }

    const ro = new ResizeObserver(() => {
      if (el.clientWidth > 0) Plotly.Plots.resize(el);
    });
    ro.observe(el);

    return () => {
      ro.disconnect();
    };
  }, [data, layout, config, palette, onPointClick]);

  useEffect(() => {
    const el = ref.current;
    return () => {
      if (el) Plotly.purge(el);
    };
  }, []);

  return <div ref={ref} style={{ width: "100%", height }} />;
}
