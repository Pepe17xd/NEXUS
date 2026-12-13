"""Adaptador HTTP NVIDIA Nemotron y contrato del proveedor de chat."""

from __future__ import annotations

import json
import re
import ssl
import time
from collections.abc import Callable, Iterator, Sequence
from typing import Any, Protocol

import httpx
from pydantic import ValidationError

from .configuracion import ConfiguracionLLM, ErrorConfiguracionLLM
from .contratos import DefinicionHerramienta, MensajeLLM, RespuestaLLM, ToolCallLLM, UsoLLM

URL_BASE_NVIDIA = "https://integrate.api.nvidia.com/v1"
URL_CHAT_NVIDIA = f"{URL_BASE_NVIDIA}/chat/completions"
ESTADOS_REINTENTABLES = frozenset({429, 500, 502, 503, 504})


class ErrorLLM(RuntimeError):
    """Error sanitizado de inferencia, sin contenido de petición ni credenciales."""


class ErrorAutenticacionLLM(ErrorLLM):
    """La clave fue rechazada o no tiene acceso al modelo."""

    def __init__(
        self,
        mensaje: str,
        *,
        codigo_http: int | None = None,
        id_solicitud: str | None = None,
        intentos: int = 1,
    ) -> None:
        self.codigo_http = codigo_http
        self.id_solicitud = id_solicitud
        self.intentos = intentos
        super().__init__(mensaje)


class ErrorHTTPModelo(ErrorLLM):
    """El servicio remoto respondió con un estado HTTP no recuperable."""

    def __init__(self, estado: int, *, id_solicitud: str | None = None, intentos: int = 1) -> None:
        self.estado = estado
        self.id_solicitud = id_solicitud
        self.intentos = intentos
        super().__init__(f"El servicio de inferencia respondió con HTTP {estado}.")


class ErrorTiempoLLM(ErrorLLM):
    """La solicitud excedió el tiempo configurado."""

    def __init__(self, mensaje: str, *, fase: str = "espera_respuesta", intentos: int = 1) -> None:
        self.fase = fase
        self.intentos = intentos
        super().__init__(mensaje)


class ErrorTransporteLLM(ErrorLLM):
    """No se pudo establecer comunicación con el servicio configurado."""

    def __init__(self, mensaje: str, *, fase: str = "transporte", intentos: int = 1) -> None:
        self.fase = fase
        self.intentos = intentos
        super().__init__(mensaje)


class ErrorRespuestaLLM(ErrorLLM):
    """La respuesta remota no coincide con el contrato de chat esperado."""


class ProveedorChat(Protocol):
    """Interfaz mínima para desacoplar supervisor y proveedor."""

    def completar(
        self,
        mensajes: Sequence[MensajeLLM],
        *,
        herramientas: Sequence[DefinicionHerramienta] = (),
        tool_choice: str | dict[str, Any] | None = None,
    ) -> RespuestaLLM: ...

    def transmitir(self, mensajes: Sequence[MensajeLLM]) -> Iterator[str]: ...


class ProveedorNemotron:
    """Llama a Nemotron mediante HTTP sin filtrar secretos en trazas o errores."""

    def __init__(
        self,
        configuracion: ConfiguracionLLM,
        *,
        cliente_http: httpx.Client | None = None,
        registrar: Callable[[dict[str, object]], None] | None = None,
        pausa_reintento: Callable[[float], None] = time.sleep,
    ) -> None:
        if configuracion.proveedor != "nvidia" or configuracion.api_key is None:
            raise ErrorConfiguracionLLM("El proveedor NVIDIA requiere NEXUS_LLM_PROVIDER=nvidia y NVIDIA_API_KEY.")
        self._configuracion = configuracion
        self._cliente_propio = cliente_http is None
        self._cliente = cliente_http or httpx.Client(
            timeout=httpx.Timeout(configuracion.timeout_segundos),
            follow_redirects=False,
            trust_env=False,
            verify=ssl.create_default_context(),
        )
        self._registrar = registrar
        self._pausa_reintento = pausa_reintento
        self._id_ejecucion: str | None = None

    def establecer_id_ejecucion(self, id_ejecucion: str) -> None:
        """Asocia metadatos posteriores del proveedor con la ejecución NEXUS actual."""
        if not id_ejecucion or len(id_ejecucion) > 80 or not re.fullmatch(r"[a-zA-Z0-9_.-]+", id_ejecucion):
            raise ValueError("El identificador de ejecución para observabilidad no es válido.")
        self._id_ejecucion = id_ejecucion

    def cerrar(self) -> None:
        """Cierra únicamente el cliente HTTP que creó el adaptador."""
        if self._cliente_propio:
            self._cliente.close()

    def __enter__(self) -> ProveedorNemotron:
        return self

    def __exit__(self, *_: object) -> None:
        self.cerrar()

    def _cabeceras(self, aceptar: str = "application/json") -> dict[str, str]:
        clave = self._configuracion.api_key
        if clave is None:
            raise ErrorConfiguracionLLM("No se configuró NVIDIA_API_KEY.")
        return {
            "Authorization": f"Bearer {clave.get_secret_value()}",
            "Content-Type": "application/json",
            "Accept": aceptar,
        }

    def _cuerpo(
        self,
        mensajes: Sequence[MensajeLLM],
        herramientas: Sequence[DefinicionHerramienta] = (),
        tool_choice: str | dict[str, Any] | None = None,
        *,
        stream: bool = False,
    ) -> dict[str, object]:
        cuerpo: dict[str, object] = {
            "model": self._configuracion.modelo,
            "messages": [mensaje.model_dump(exclude_none=True) for mensaje in mensajes],
            "max_tokens": self._configuracion.max_tokens,
            "reasoning_effort": self._configuracion.reasoning_effort,
            "chat_template_kwargs": {
                "enable_thinking": self._configuracion.reasoning_effort != "none",
                **({"force_nonempty_content": True} if herramientas else {}),
            },
            "stream": stream,
        }
        if herramientas:
            cuerpo["tools"] = [herramienta.model_dump() for herramienta in herramientas]
            if tool_choice is not None:
                cuerpo["tool_choice"] = tool_choice
        return cuerpo

    def completar(
        self,
        mensajes: Sequence[MensajeLLM],
        *,
        herramientas: Sequence[DefinicionHerramienta] = (),
        tool_choice: str | dict[str, Any] | None = None,
    ) -> RespuestaLLM:
        """Solicita una respuesta y valida su forma antes de exponerla al flujo."""
        if not mensajes:
            raise ValueError("La conversación debe contener al menos un mensaje.")
        cuerpo = self._cuerpo(mensajes, herramientas, tool_choice)
        inicio = time.monotonic()
        try:
            respuesta, intentos = self._post_con_reintento(cuerpo)
        except ErrorAutenticacionLLM as error:
            self._registrar_evento(
                "autenticacion_rechazada",
                inicio,
                codigo_http=error.codigo_http,
                id_solicitud=error.id_solicitud,
                intentos=error.intentos,
                diagnostico={"fase": "respuesta_http", "clase_error": type(error).__name__},
            )
            raise
        except ErrorHTTPModelo as error:
            self._registrar_evento(
                f"error_http_{error.estado}",
                inicio,
                codigo_http=error.estado,
                id_solicitud=error.id_solicitud,
                intentos=error.intentos,
                diagnostico={"fase": "respuesta_http", "clase_error": type(error).__name__},
            )
            raise
        except ErrorTiempoLLM as error:
            self._registrar_evento(
                "timeout",
                inicio,
                intentos=error.intentos,
                diagnostico=self._diagnosticar_excepcion(error.__cause__, error.fase),
            )
            raise
        except ErrorTransporteLLM as error:
            self._registrar_evento(
                "error_transporte",
                inicio,
                intentos=error.intentos,
                diagnostico=self._diagnosticar_excepcion(error.__cause__, error.fase),
            )
            raise
        try:
            respuesta_normalizada = self._normalizar(respuesta.json())
        except (ValueError, TypeError, ValidationError, KeyError, IndexError) as error:
            self._registrar_evento(
                "respuesta_malformada",
                inicio,
                codigo_http=respuesta.status_code,
                id_solicitud=self._id_solicitud(respuesta),
                intentos=intentos,
            )
            raise ErrorRespuestaLLM("El servicio devolvió una respuesta de chat malformada.") from error
        self._registrar_evento(
            "completada",
            inicio,
            respuesta_normalizada,
            codigo_http=respuesta.status_code,
            id_solicitud=self._id_solicitud(respuesta),
            intentos=intentos,
        )
        return respuesta_normalizada

    def transmitir(self, mensajes: Sequence[MensajeLLM]) -> Iterator[str]:
        """Emite deltas de contenido SSE; no interpreta deltas como herramientas."""
        if not mensajes:
            raise ValueError("La conversación debe contener al menos un mensaje.")
        inicio = time.monotonic()
        cuerpo = self._cuerpo(mensajes, stream=True)
        try:
            with self._cliente.stream(
                "POST",
                URL_CHAT_NVIDIA,
                headers=self._cabeceras("text/event-stream"),
                json=cuerpo,
            ) as respuesta:
                if respuesta.status_code in (401, 403):
                    self._registrar_evento("stream_autenticacion_rechazada", inicio)
                    raise ErrorAutenticacionLLM("NVIDIA rechazó la autenticación o los permisos del modelo.")
                if respuesta.status_code >= 400:
                    self._registrar_evento(f"stream_error_http_{respuesta.status_code}", inicio)
                    raise ErrorHTTPModelo(respuesta.status_code)
                for linea in respuesta.iter_lines():
                    if not linea or not linea.startswith("data:"):
                        continue
                    fragmento = linea[5:].strip()
                    if fragmento == "[DONE]":
                        self._registrar_evento("stream_completado", inicio)
                        return
                    try:
                        evento = json.loads(fragmento)
                        delta = evento["choices"][0].get("delta", {})
                        texto = delta.get("content")
                    except (ValueError, TypeError, KeyError, IndexError) as error:
                        self._registrar_evento("stream_respuesta_malformada", inicio)
                        raise ErrorRespuestaLLM("El servicio devolvió un evento SSE malformado.") from error
                    if isinstance(texto, str) and texto:
                        yield texto
        except httpx.TimeoutException as error:
            self._registrar_evento("stream_timeout", inicio)
            raise ErrorTiempoLLM("La transmisión de inferencia excedió el tiempo configurado.") from error
        except httpx.RequestError as error:
            self._registrar_evento("stream_transporte_error", inicio)
            raise ErrorTransporteLLM("No se pudo completar la transmisión de inferencia.") from error

    def _post_con_reintento(self, cuerpo: dict[str, object]) -> tuple[httpx.Response, int]:
        intentos = self._configuracion.reintentos + 1
        for intento in range(intentos):
            try:
                respuesta = self._cliente.post(URL_CHAT_NVIDIA, headers=self._cabeceras(), json=cuerpo)
            except (httpx.ConnectTimeout, httpx.ConnectError) as error:
                if intento + 1 < intentos:
                    self._pausa_reintento(0.2 * (2**intento))
                    continue
                raise ErrorTransporteLLM(
                    "No se pudo establecer comunicación con NVIDIA.",
                    fase=self._fase_excepcion(error),
                    intentos=intento + 1,
                ) from error
            except httpx.TimeoutException as error:
                raise ErrorTiempoLLM(
                    "La solicitud de inferencia excedió el tiempo configurado.",
                    fase=self._fase_excepcion(error),
                    intentos=intento + 1,
                ) from error
            except httpx.RequestError as error:
                raise ErrorTransporteLLM(
                    "Falló la comunicación con el servicio de inferencia.",
                    fase=self._fase_excepcion(error),
                    intentos=intento + 1,
                ) from error

            if respuesta.status_code in (401, 403):
                raise ErrorAutenticacionLLM(
                    "NVIDIA rechazó la autenticación o los permisos del modelo.",
                    codigo_http=respuesta.status_code,
                    id_solicitud=self._id_solicitud(respuesta),
                    intentos=intento + 1,
                )
            if respuesta.status_code in ESTADOS_REINTENTABLES and intento + 1 < intentos:
                self._pausa_reintento(0.2 * (2**intento))
                continue
            if respuesta.status_code >= 400:
                raise ErrorHTTPModelo(
                    respuesta.status_code,
                    id_solicitud=self._id_solicitud(respuesta),
                    intentos=intento + 1,
                )
            return respuesta, intento + 1
        raise ErrorTransporteLLM("No se obtuvo una respuesta del servicio de inferencia.", intentos=intentos)

    @staticmethod
    def _id_solicitud(respuesta: httpx.Response) -> str | None:
        """Devuelve solo identificadores de traza del proveedor, nunca cabeceras de autenticación."""
        for cabecera in ("x-request-id", "request-id", "nv-request-id"):
            valor = respuesta.headers.get(cabecera)
            if isinstance(valor, str) and valor and len(valor) <= 200 and all(
                caracter.isprintable() for caracter in valor
            ):
                return valor
        return None

    @staticmethod
    def _fase_excepcion(error: BaseException) -> str:
        if isinstance(error, (httpx.ConnectTimeout, httpx.ConnectError)):
            return "establecimiento_conexion"
        if isinstance(error, (httpx.ReadTimeout, httpx.RemoteProtocolError)):
            return "espera_o_lectura_respuesta"
        if isinstance(error, (httpx.WriteTimeout, httpx.WriteError)):
            return "envio_solicitud"
        if isinstance(error, httpx.PoolTimeout):
            return "espera_cliente_http"
        return "transporte_http"

    def _diagnosticar_excepcion(self, error: BaseException | None, fase: str) -> dict[str, object]:
        """Registra la cadena causal tipada, con mensajes saneados y sin cabeceras ni cuerpos."""
        cadena: list[dict[str, str]] = []
        actual = error
        while actual is not None and len(cadena) < 5:
            cadena.append(
                {
                    "clase": type(actual).__name__,
                    "mensaje_sanitizado": self._sanitizar_mensaje(str(actual)),
                }
            )
            actual = actual.__cause__ or actual.__context__
        raiz = cadena[-1] if cadena else {"clase": "desconocida", "mensaje_sanitizado": "sin causa anidada"}
        return {
            "fase": fase,
            "clase_excepcion_original": raiz["clase"],
            "mensaje_sanitizado": raiz["mensaje_sanitizado"],
            "cadena_causas": cadena,
        }

    def _sanitizar_mensaje(self, mensaje: str) -> str:
        texto = mensaje
        clave = self._configuracion.api_key
        if clave is not None:
            secreto = clave.get_secret_value()
            if secreto:
                texto = texto.replace(secreto, "[REDACTADO]")
        texto = re.sub(r"(?i)bearer\s+[^\s,;]+", "Bearer [REDACTADO]", texto)
        texto = re.sub(
            r"(?i)(api[_-]?key|token|secret|password|authorization)\s*[:=]\s*[^\s,;]+",
            r"\1=[REDACTADO]",
            texto,
        )
        texto = re.sub(r"https?://[^\s'\"<>]+", "[URL_REMOTA]", texto)
        return texto[:500]

    def sanitizar_diagnostico(self, mensaje: str) -> str:
        """Permite a la capa de flujo sanear errores con la credencial configurada en memoria."""
        return self._sanitizar_mensaje(mensaje)

    @staticmethod
    def _normalizar(datos: object) -> RespuestaLLM:
        if not isinstance(datos, dict):
            raise TypeError("La respuesta debe ser un objeto JSON.")
        opciones = datos.get("choices")
        if not isinstance(opciones, list) or not opciones:
            raise ValueError("Falta la lista de opciones de chat.")
        mensaje = opciones[0].get("message")
        if not isinstance(mensaje, dict):
            raise TypeError("La opción no contiene un mensaje válido.")
        llamadas: list[ToolCallLLM] = []
        tool_calls = mensaje.get("tool_calls", [])
        if not isinstance(tool_calls, list):
            raise TypeError("La lista de tool calls no es válida.")
        for llamada in tool_calls:
            if not isinstance(llamada, dict):
                raise TypeError("Una tool call no es un objeto.")
            funcion = llamada.get("function")
            if not isinstance(funcion, dict):
                raise TypeError("Una tool call no contiene función.")
            argumentos_crudos = funcion.get("arguments", "{}")
            argumentos = json.loads(argumentos_crudos) if isinstance(argumentos_crudos, str) else argumentos_crudos
            if not isinstance(argumentos, dict):
                raise TypeError("Los argumentos de la tool call deben ser un objeto JSON.")
            llamadas.append(
                ToolCallLLM.model_validate(
                    {"id": llamada.get("id"), "nombre": funcion.get("name"), "argumentos": argumentos}
                )
            )
        uso_crudo = datos.get("usage") or {}
        if not isinstance(uso_crudo, dict):
            uso_crudo = {}
        uso = UsoLLM(
            prompt_tokens=uso_crudo.get("prompt_tokens"),
            completion_tokens=uso_crudo.get("completion_tokens"),
            total_tokens=uso_crudo.get("total_tokens"),
        )
        razon_fin = opciones[0].get("finish_reason")
        contenido = mensaje.get("content")
        if contenido is not None and not isinstance(contenido, str):
            raise TypeError("El contenido de chat debe ser texto o nulo.")
        return RespuestaLLM.model_validate(
            {
                "id": datos.get("id"),
                "modelo": datos.get("model"),
                "contenido": contenido,
                "llamadas_herramienta": llamadas,
                "uso": uso,
                "razon_fin": razon_fin,
            }
        )

    def _registrar_evento(
        self,
        estado: str,
        inicio: float,
        respuesta: RespuestaLLM | None = None,
        *,
        codigo_http: int | None = None,
        id_solicitud: str | None = None,
        intentos: int | None = None,
        diagnostico: dict[str, object] | None = None,
    ) -> None:
        if self._registrar is None:
            return
        evento: dict[str, object] = {
            "evento": "llm",
            "proveedor": "nvidia",
            "modelo": self._configuracion.modelo,
            "estado": estado,
            "duracion_segundos": round(time.monotonic() - inicio, 4),
        }
        if self._id_ejecucion is not None:
            evento["id_ejecucion"] = self._id_ejecucion
        if codigo_http is not None:
            evento["codigo_http"] = codigo_http
        if id_solicitud is not None:
            evento["id_solicitud"] = id_solicitud
        if intentos is not None:
            evento["intentos_http"] = intentos
        if diagnostico:
            evento["diagnostico"] = diagnostico
        if respuesta is not None:
            evento.update(
                {
                    "id_respuesta": respuesta.id,
                    "prompt_tokens": respuesta.uso.prompt_tokens,
                    "completion_tokens": respuesta.uso.completion_tokens,
                    "total_tokens": respuesta.uso.total_tokens,
                    "uso_modelo": {
                        "entrada": respuesta.uso.prompt_tokens,
                        "salida": respuesta.uso.completion_tokens,
                        "total": respuesta.uso.total_tokens,
                    },
                    "llamadas_herramienta": len(respuesta.llamadas_herramienta),
                }
            )
        self._registrar(evento)
