import { useEffect, useState } from "react";

/**
 * Load `load(signal)` again whenever `key` changes. The previous data stays on screen while the
 * next one loads, so changing a filter does not make the page jump.
 */
export default function useFetch(load, key) {
  const [state, setState] = useState({ data: null, error: null });

  useEffect(() => {
    const controller = new AbortController();
    setState((previous) => ({ ...previous, error: null }));
    load(controller.signal)
      .then((data) => setState({ data, error: null }))
      .catch((error) => {
        if (!controller.signal.aborted) setState({ data: null, error: error.message });
      });
    return () => controller.abort();
    // `key` stands for everything `load` reads.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);

  return state;
}
