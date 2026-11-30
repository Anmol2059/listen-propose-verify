import Hero from "@/components/Hero";
import Walkthrough from "@/components/Walkthrough";
import { Audit, Cite, Footer, Method, Results, Summary } from "@/components/Sections";

export default function Page() {
  return (
    <main>
      <Hero />
      <Summary />
      <Results />
      <Walkthrough />
      <Audit />
      <Method />
      <Cite />
      <Footer />
    </main>
  );
}
