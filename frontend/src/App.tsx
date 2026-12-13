import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { ThemeProvider } from "@/context/ThemeContext";
import { Layout } from "@/components/Layout";
import { OverviewPage } from "@/pages/OverviewPage";
import { MethodologyPage } from "@/pages/MethodologyPage";
import { PlayersPage } from "@/pages/PlayersPage";
import { TeamsPage } from "@/pages/TeamsPage";
import { ScoutingPage } from "@/pages/ScoutingPage";
import { ValidationPage } from "@/pages/ValidationPage";

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      refetchOnWindowFocus: false,
      retry: 1,
    },
  },
});

export function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <ThemeProvider>
        <BrowserRouter>
          <Layout>
            <Routes>
              <Route path="/" element={<OverviewPage />} />
              <Route path="/donnees" element={<MethodologyPage />} />
              <Route path="/axe-1-joueurs" element={<PlayersPage />} />
              <Route path="/axe-2-equipes" element={<TeamsPage />} />
              <Route path="/axe-3-recrutement" element={<ScoutingPage />} />
              <Route path="/validation" element={<ValidationPage />} />
              <Route path="*" element={<Navigate to="/" replace />} />
            </Routes>
          </Layout>
        </BrowserRouter>
      </ThemeProvider>
    </QueryClientProvider>
  );
}
