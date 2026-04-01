import time
import requests
from typing import Dict, Any


class OllamaGenerator:
    """
    Encapsula la comunicación con Ollama para generar respuestas
    usando un modelo local (ej. llama3).
    """

    def __init__(
        self,
        model_name: str = "llama3",
        base_url: str = "http://localhost:11434/api/generate",
        timeout: int = 300,
        temperature: float = 0.2,
        top_p: float = 0.9,
        num_predict: int = 220,
        keep_alive: str = "10m"
    ):
        """
        :param model_name: nombre del modelo en Ollama
        :param base_url: endpoint de generación
        :param timeout: tiempo máximo de espera en segundos
        :param temperature: controla creatividad (más bajo = más preciso)
        :param top_p: control adicional de muestreo
        :param num_predict: máximo de tokens de salida
        :param keep_alive: mantiene el modelo cargado en RAM
        """
        self.model_name = model_name
        self.base_url = base_url
        self.timeout = timeout
        self.temperature = temperature
        self.top_p = top_p
        self.num_predict = num_predict
        self.keep_alive = keep_alive

    def generate(self, prompt: str) -> Dict[str, Any]:
        """
        Genera una respuesta usando Ollama.

        :param prompt: prompt final a enviar al modelo
        :return: diccionario con respuesta, latencia y modelo
        """
        if not prompt or not prompt.strip():
            return {
                "response": "No se proporcionó un prompt válido.",
                "latency_ms": 0,
                "model": self.model_name,
                "status": "error"
            }

        start_time = time.time()

        try:
            response_text = self._call_ollama(prompt)
            latency_ms = int((time.time() - start_time) * 1000)

            cleaned_response = self._clean_response(response_text)

            if not cleaned_response:
                cleaned_response = "No encontré esa información en los documentos disponibles."

            return {
                "response": cleaned_response,
                "latency_ms": latency_ms,
                "model": self.model_name,
                "status": "success"
            }

        except requests.exceptions.Timeout:
            latency_ms = int((time.time() - start_time) * 1000)
            return {
                "response": "El modelo tardó demasiado en responder.",
                "latency_ms": latency_ms,
                "model": self.model_name,
                "status": "timeout"
            }

        except requests.exceptions.ConnectionError:
            latency_ms = int((time.time() - start_time) * 1000)
            return {
                "response": "No se pudo conectar con Ollama. Verifica que esté ejecutándose localmente.",
                "latency_ms": latency_ms,
                "model": self.model_name,
                "status": "connection_error"
            }

        except Exception as e:
            latency_ms = int((time.time() - start_time) * 1000)
            return {
                "response": f"Ocurrió un error generando la respuesta: {str(e)}",
                "latency_ms": latency_ms,
                "model": self.model_name,
                "status": "error"
            }

    def _call_ollama(self, prompt: str) -> str:
        """
        Hace la llamada HTTP a Ollama.
        """
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": self.temperature,
                "top_p": self.top_p,
                "num_predict": self.num_predict
            }
        }

        response = requests.post(
            self.base_url,
            json=payload,
            timeout=self.timeout
        )

        response.raise_for_status()

        data = response.json()

        if "response" not in data:
            raise ValueError("La respuesta de Ollama no contiene el campo 'response'.")

        return data["response"]

    def _clean_response(self, text: str) -> str:
        """
        Limpia la salida del modelo para evitar ruido típico de LLM.
        """
        if not text:
            return ""

        cleaned = text.strip()

        # eliminar repeticiones accidentales de encabezados
        junk_prefixes = [
            "RESPUESTA:",
            "Respuesta:",
            "Asistente:",
            "Bot:"
        ]

        for prefix in junk_prefixes:
            if cleaned.startswith(prefix):
                cleaned = cleaned[len(prefix):].strip()

        # evitar respuestas absurdamente largas
        max_chars = 1800
        if len(cleaned) > max_chars:
            cleaned = cleaned[:max_chars].rstrip() + "..."

        return cleaned

    def health_check(self) -> Dict[str, Any]:
        """
        Verifica si Ollama está disponible y responde correctamente.
        """
        test_prompt = "Responde únicamente con la palabra: OK"

        result = self.generate(test_prompt)

        return {
            "available": result["status"] == "success",
            "model": self.model_name,
            "latency_ms": result["latency_ms"],
            "raw_response": result["response"],
            "status": result["status"]
        }