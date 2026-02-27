"""
Async vector environment (ported from gym==0.22.0 to gymnasium).

Use terminated/truncated instead of done.
Disable auto-reset after done. Reset in MultiStepWrapper instead.
Add reset_arg() that allows all environments with different options.
Add reset_one_arg() that allows resetting a single environment with options.
Add render().
"""

from typing import Optional, Union, List, Any, Dict as TypingDict, Tuple
import numpy as np
import multiprocessing as mp
import time
import sys
import logging
from enum import Enum
from copy import deepcopy
import os
import traceback

import gymnasium as gym

from .vector_env import VectorEnv
from gymnasium.error import (
    AlreadyPendingCallError,
    NoAsyncCallError,
    ClosedEnvironmentError,
    CustomSpaceError,
)
from gymnasium.vector.utils import (
    create_shared_memory,
    create_empty_array,
    write_to_shared_memory,
    read_from_shared_memory,
    concatenate,
    iterate,
    CloudpickleWrapper,
    clear_mpi_env_vars,
)

logger = logging.getLogger(__name__)

__all__ = ["AsyncVectorEnv"]


class AsyncState(Enum):
    DEFAULT = "default"
    WAITING_RESET = "reset"
    WAITING_STEP = "step"
    WAITING_CALL = "call"


class AsyncVectorEnv(VectorEnv):
    def __init__(
        self,
        env_fns,
        dummy_env_fn=None,
        observation_space=None,
        action_space=None,
        shared_memory=True,
        copy=True,
        context=None,
        daemon=True,
        worker=None,
        delay_init=False,
    ):
        ctx = mp.get_context(context)
        self.env_fns = env_fns
        self.shared_memory = shared_memory
        self.copy = copy

        current_dummy_env_fn = dummy_env_fn if dummy_env_fn is not None else env_fns[0]
        
        dummy_env = current_dummy_env_fn()
        self.metadata = dummy_env.metadata if hasattr(dummy_env, 'metadata') else {'render.modes': [], 'render_fps': 50}

        obs_space_from_dummy = observation_space if observation_space is not None else dummy_env.observation_space
        act_space_from_dummy = action_space if action_space is not None else dummy_env.action_space
        
        if hasattr(dummy_env, 'close') and callable(dummy_env.close):
            dummy_env.close()
        del dummy_env

        super().__init__(
            num_envs=len(env_fns),
            observation_space=obs_space_from_dummy,
            action_space=act_space_from_dummy,
        )

        if self.shared_memory:
            try:
                self._obs_buffer = create_shared_memory(
                    self.single_observation_space, n=self.num_envs, ctx=ctx
                )
                self.observations = read_from_shared_memory(
                    self.single_observation_space, self._obs_buffer, n=self.num_envs
                )
            except CustomSpaceError as e: 
                 raise # Re-raise original error
            except Exception as e_sm:
                 # Consider logging this with logger instead of print if it's an unexpected path
                 # print(f"AsyncVectorEnv.__init__: Generic error creating shared memory: {e_sm}")
                 # traceback.print_exc()
                 raise
        else:
            self._obs_buffer = None
            self.observations = create_empty_array(
                self.single_observation_space, n=self.num_envs, fn=np.zeros
            )

        self.parent_pipes, self.processes = [], []
        self.error_queue = ctx.Queue()
        target_worker_fn = _worker_shared_memory if self.shared_memory else _worker
        actual_target_worker = worker if worker is not None else target_worker_fn

        with clear_mpi_env_vars():
            for idx, env_fn_for_worker in enumerate(self.env_fns):
                parent_pipe, child_pipe = ctx.Pipe()
                process = ctx.Process(
                    target=actual_target_worker,
                    name=f"Worker<{type(self).__name__}>-{idx}",
                    args=(
                        idx,
                        CloudpickleWrapper(env_fn_for_worker),
                        child_pipe,
                        parent_pipe,
                        self._obs_buffer, 
                        self.error_queue,
                    ),
                )
                self.parent_pipes.append(parent_pipe)
                self.processes.append(process)
                process.daemon = daemon
                process.start()
                child_pipe.close()
                if delay_init:
                    time.sleep(0.1)
        
        self.closed = False 
        self._state = AsyncState.DEFAULT

    def _assert_is_running(self):
        if self.closed:
            raise ClosedEnvironmentError(
                f"Trying to operate on `{type(self).__name__}`, after a call to `close()`."
            )

    def seed(self, seed: Optional[Union[int, List[int]]] = None):
        self._assert_is_running()
        if seed is None:
            seeds = [None for _ in range(self.num_envs)]
        elif isinstance(seed, int):
            seeds = [seed + i for i in range(self.num_envs)]
        elif isinstance(seed, list):
            seeds = seed
        else:
            raise TypeError(f"Expected None, int, or list for seed, got {type(seed)}")

        if len(seeds) != self.num_envs:
            raise ValueError(
                f"Seed list length ({len(seeds)}) must match num_envs ({self.num_envs})."
            )
        
        if self._state != AsyncState.DEFAULT:
            raise AlreadyPendingCallError(
                f"Calling `seed` while waiting for a pending call to `{self._state.value}` to complete.",
                self._state.value,
            )

        active_pipes_indices = []
        for i, pipe in enumerate(self.parent_pipes):
            if pipe is not None and not pipe.closed:
                 pipe.send(("seed", seeds[i]))
                 active_pipes_indices.append(i)
        
        received_acks = []
        successes_for_all = [False] * self.num_envs 

        for i_idx, pipe_idx in enumerate(active_pipes_indices): # Iterate based on sent commands
            pipe = self.parent_pipes[pipe_idx]
            try:
                ack = pipe.recv() 
                if isinstance(ack, tuple) and len(ack) == 2:
                    successes_for_all[pipe_idx] = ack[1]
                else:
                    logger.error(f"AsyncVectorEnv.seed: Worker {pipe_idx} sent malformed ack: {ack}")
            except (EOFError, BrokenPipeError) as e:
                logger.error(f"AsyncVectorEnv.seed: Pipe error for worker {pipe_idx} during recv: {e}.")
                if self.parent_pipes[pipe_idx] is not None and not self.parent_pipes[pipe_idx].closed: self.parent_pipes[pipe_idx].close()
                self.parent_pipes[pipe_idx] = None
            except Exception as e_recv:
                logger.error(f"AsyncVectorEnv.seed: Unexpected error for worker {pipe_idx} during recv: {e_recv}")
        
        self._raise_if_errors(successes_for_all)

    def reset_async(
        self,
        seed: Optional[Union[int, List[int]]] = None,
        return_info: bool = False, 
        options: Optional[dict] = None, 
    ):
        self._assert_is_running()

        if seed is None:
            seed_list = [None for _ in range(self.num_envs)]
        elif isinstance(seed, int):
            seed_list = [seed + i for i in range(self.num_envs)]
        elif isinstance(seed, list):
             seed_list = seed
        else:
            raise TypeError(f"Expected None, int or list for seed, got {type(seed)}")
        
        if len(seed_list) != self.num_envs:
            raise ValueError(f"Length of seed list ({len(seed_list)}) must match num_envs ({self.num_envs})")

        if self._state != AsyncState.DEFAULT:
            raise AlreadyPendingCallError(
                f"Calling `reset_async` while waiting for a pending call to `{self._state.value}` to complete",
                self._state.value,
            )

        for i, pipe in enumerate(self.parent_pipes):
            if pipe is None or pipe.closed: continue
            single_kwargs = {}
            if seed_list[i] is not None:
                single_kwargs["seed"] = seed_list[i]
            if return_info:
                single_kwargs["return_info"] = return_info
            if options is not None: 
                single_kwargs["options"] = options
            
            pipe.send(("reset", single_kwargs))
        self._state = AsyncState.WAITING_RESET

    def reset_wait(
        self,
        timeout: Optional[float] = None,
        seed: Optional[int] = None, 
        return_info: bool = False,
        options: Optional[dict] = None, 
    ) -> Union[Any, Tuple[Any, List[TypingDict[str, Any]]]]:
        self._assert_is_running()
        if self._state != AsyncState.WAITING_RESET:
            raise NoAsyncCallError(
                "Calling `reset_wait` without any prior call to `reset_async`.",
                AsyncState.WAITING_RESET.value,
            )

        if not self._poll(timeout):
            self._state = AsyncState.DEFAULT
            raise mp.TimeoutError(
                f"The call to `reset_wait` has timed out after {timeout} second(s)."
            )

        full_ipc_items, successes_for_all = self._collect_responses_from_pipes()
        self._raise_if_errors(successes_for_all)
        self._state = AsyncState.DEFAULT
        
        payloads_from_workers = [item[0] if item else None for item in full_ipc_items]

        observations_from_payload = []
        infos_from_payload = []

        for i, payload_item in enumerate(payloads_from_workers):
            if successes_for_all[i] and isinstance(payload_item, tuple) and len(payload_item) == 2:
                obs_part, info_part = payload_item
                observations_from_payload.append(obs_part)
                infos_from_payload.append(info_part)
            elif successes_for_all[i] and not self.shared_memory: 
                observations_from_payload.append(payload_item) 
                infos_from_payload.append({}) 
            elif successes_for_all[i] and self.shared_memory: 
                observations_from_payload.append(None) 
                infos_from_payload.append({})
            else: 
                observations_from_payload.append(None if self.shared_memory else create_empty_array(self.single_observation_space, n=1, fn=np.zeros)[0])
                infos_from_payload.append({})

        if not self.shared_memory:
            if observations_from_payload: 
                valid_obs_for_concat = [obs for i, obs in enumerate(observations_from_payload) if successes_for_all[i] and obs is not None]
                if valid_obs_for_concat :
                     self.observations = concatenate(
                        self.single_observation_space, valid_obs_for_concat, self.observations
                    )
        
        if return_info:
            return (deepcopy(self.observations) if self.copy else self.observations), infos_from_payload
        else:
            return deepcopy(self.observations) if self.copy else self.observations

    def step_async(self, actions):
        self._assert_is_running() 
        if self._state != AsyncState.DEFAULT:
            raise AlreadyPendingCallError(
                f"Calling `step_async` while waiting for a pending call to `{self._state.value}` to complete.",
                self._state.value,
            )

        actions_iter = iterate(self.action_space, actions)
        sent_count = 0
        for i, (pipe, action_for_worker) in enumerate(zip(self.parent_pipes, actions_iter)):
            if pipe is not None and not pipe.closed:
                try:
                    pipe.send(("step", action_for_worker))
                    sent_count += 1
                except Exception as e_send:
                    logger.error(f"AsyncVectorEnv.step_async: ERROR sending 'step' to Worker ID {i} - {type(e_send).__name__}: {e_send}")
                    if self.parent_pipes[i] is not None and not self.parent_pipes[i].closed:
                        self.parent_pipes[i].close()
                    self.parent_pipes[i] = None 
        
        if sent_count < len([p for p in self.parent_pipes if p is not None and not p.closed]): # Check against live pipes
            logger.warning(f"AsyncVectorEnv.step_async: Not all active workers received 'step' command (sent {sent_count} of {len([p for p in self.parent_pipes if p is not None and not p.closed])}).")

        self._state = AsyncState.WAITING_STEP

    def step_wait(self, timeout: Optional[float] = None) -> Tuple[Any, np.ndarray, np.ndarray, np.ndarray, List[TypingDict[str, Any]]]:
        self._assert_is_running()
        if self._state != AsyncState.WAITING_STEP:
            raise NoAsyncCallError(
                "Calling `step_wait` without any prior call to `step_async`.",
                AsyncState.WAITING_STEP.value,
            )

        if not self._poll(timeout):
            self._state = AsyncState.DEFAULT
            raise mp.TimeoutError(
                f"The call to `step_wait` has timed out after {timeout} second(s)."
            )

        full_ipc_items, successes_for_all = self._collect_responses_from_pipes()
        self._raise_if_errors(successes_for_all)
        self._state = AsyncState.DEFAULT
        
        payloads_from_workers = [item[0] if item else (None, 0.0, True, False, {}) for item in full_ipc_items] # Provide default payload if item is None

        obs_parts, rewards, terminates, truncates, infos = zip(*payloads_from_workers) if payloads_from_workers else ([], [], [], [], [])
        
        if not self.shared_memory:
            valid_obs_parts = [obs for i, obs in enumerate(obs_parts) if successes_for_all[i] and obs is not None]
            if valid_obs_parts:
                 self.observations = concatenate(
                    self.single_observation_space,
                    valid_obs_parts, 
                    self.observations,
                )

        return (
            deepcopy(self.observations) if self.copy else self.observations,
            np.array(rewards, dtype=np.float32),
            np.array(terminates, dtype=np.bool_),
            np.array(truncates, dtype=np.bool_),
            list(infos),
        )

    def _collect_responses_from_pipes(self) -> Tuple[List[Optional[Tuple[Any, bool]]], List[bool]]:
        full_ipc_items = [] 
        successes_for_all = [False] * self.num_envs

        for i, pipe in enumerate(self.parent_pipes):
            if pipe is not None and not pipe.closed:
                try:
                    received_item = pipe.recv() 
                    if not (isinstance(received_item, tuple) and len(received_item) == 2):
                        logger.error(f"AsyncVectorEnv: Worker {i} sent malformed IPC data: {received_item}")
                        full_ipc_items.append( (None, False) )
                        successes_for_all[i] = False
                    else:
                        full_ipc_items.append(received_item)
                        successes_for_all[i] = received_item[1]
                except (EOFError, BrokenPipeError, ConnectionResetError) as e:
                    logger.error(f"AsyncVectorEnv: Pipe error for worker {i} during recv: {e}.")
                    full_ipc_items.append( (None, False) )
                    successes_for_all[i] = False
                    if self.parent_pipes[i] is not None and not self.parent_pipes[i].closed:
                        self.parent_pipes[i].close()
                    self.parent_pipes[i] = None
                except Exception as e_recv: 
                    logger.error(f"AsyncVectorEnv: Unexpected error during recv for worker {i}: {e_recv}")
                    traceback.print_exc()
                    full_ipc_items.append( (None, False) )
                    successes_for_all[i] = False
            else: 
                full_ipc_items.append( (None, False) )
                successes_for_all[i] = False
        return full_ipc_items, successes_for_all

    def call_async(self, name: str, *args, **kwargs):
        self._assert_is_running()
        if self._state != AsyncState.DEFAULT:
            raise AlreadyPendingCallError(
                f"Calling `call_async` while waiting for a pending call to `{self._state.value}` to complete.",
                self._state.value,
            )
        for pipe in self.parent_pipes:
            if pipe is not None and not pipe.closed:
                pipe.send(("_call", (name, args, kwargs)))
        self._state = AsyncState.WAITING_CALL

    def call_wait(self, timeout: Optional[float] = None) -> List[Any]:
        self._assert_is_running()
        if self._state != AsyncState.WAITING_CALL:
            raise NoAsyncCallError(
                "Calling `call_wait` without any prior call to `call_async`.",
                AsyncState.WAITING_CALL.value,
            )
        if not self._poll(timeout):
            self._state = AsyncState.DEFAULT
            raise mp.TimeoutError(
                f"The call to `call_wait` has timed out after {timeout} second(s)."
            )
        
        full_ipc_items, successes_for_all = self._collect_responses_from_pipes()
        self._raise_if_errors(successes_for_all)
        self._state = AsyncState.DEFAULT
        
        payloads_from_workers = [item[0] if item else None for item in full_ipc_items]
        return list(payloads_from_workers)

    def set_attr(self, name: str, values: Union[List[Any], Any]):
        self._assert_is_running()
        if not isinstance(values, (list, tuple)):
            values_list = [values for _ in range(self.num_envs)]
        else:
            values_list = values
        if len(values_list) != self.num_envs:
            raise ValueError(
                f"Values length ({len(values_list)}) must match num_envs ({self.num_envs})."
            )
        if self._state != AsyncState.DEFAULT:
            raise AlreadyPendingCallError(
                f"Calling `set_attr` while waiting for a pending call to `{self._state.value}` to complete.",
                self._state.value,
            )
        
        active_pipes_indices = []
        for i, pipe in enumerate(self.parent_pipes):
            if pipe is not None and not pipe.closed:
                pipe.send(("_setattr", (name, values_list[i])))
                active_pipes_indices.append(i)
        
        temp_successes_for_all_envs = [False] * self.num_envs
        
        for i_idx, pipe_idx in enumerate(active_pipes_indices):
            pipe = self.parent_pipes[pipe_idx]
            if pipe is None or pipe.closed: continue 
            try:
                ack = pipe.recv()
                if isinstance(ack, tuple) and len(ack) == 2:
                     temp_successes_for_all_envs[pipe_idx] = ack[1]
                else:
                     logger.error(f"AsyncVectorEnv.set_attr: Worker {pipe_idx} sent malformed ack: {ack}")
            except (EOFError, BrokenPipeError) as e:
                logger.error(f"AsyncVectorEnv.set_attr: Pipe error for worker {pipe_idx} during recv: {e}.")
                if self.parent_pipes[pipe_idx] is not None and not self.parent_pipes[pipe_idx].closed: self.parent_pipes[pipe_idx].close()
                self.parent_pipes[pipe_idx] = None
            except Exception as e_recv:
                logger.error(f"AsyncVectorEnv.set_attr: Unexpected error for worker {pipe_idx} during recv: {e_recv}")
        
        self._raise_if_errors(temp_successes_for_all_envs)

    def close(self, timeout: Optional[float] = None, terminate: bool = False):
        if getattr(self, 'closed', False):
            return
        self.close_extras(timeout=timeout, terminate=terminate)
        self.closed = True

    def close_extras(self, timeout: Optional[float] = None, terminate: bool = False):
        current_pending_state = self._state 
        if self._state != AsyncState.DEFAULT:
            logger.warning(
                f"Calling `close` while waiting for a pending call to `{self._state.value}` to complete."
            )
            try:
                wait_function_name = f"{self._state.value}_wait"
                if hasattr(self, wait_function_name):
                    wait_function = getattr(self, wait_function_name)
                    wait_function(timeout=timeout if timeout is not None else 0.1) 
                self._state = AsyncState.DEFAULT
            except mp.TimeoutError:
                terminate = True 
            except Exception: # Catch all other exceptions during wait
                terminate = True

        if terminate:
            for process in self.processes:
                if process.is_alive():
                    process.terminate()
        else:
            for pipe in self.parent_pipes:
                if pipe is not None and not pipe.closed:
                    try: pipe.send(("close", None))
                    except (BrokenPipeError, EOFError): pass 
                    except Exception: pass # Ignore other errors during close send
            
            for pipe in self.parent_pipes:
                if pipe is not None and not pipe.closed:
                    try: pipe.recv() 
                    except (EOFError, BrokenPipeError): pass
                    except Exception: pass 
        
        for i, pipe in enumerate(self.parent_pipes):
            if pipe is not None and not pipe.closed: pipe.close()
            self.parent_pipes[i] = None

        for process in self.processes:
            if process.is_alive():
                process.join(timeout=timeout if (timeout is not None and timeout > 0) else 1.0) 
                if process.is_alive(): process.terminate(); process.join(timeout=0.5)

    def _poll(self, timeout=None):
        self._assert_is_running()
        if timeout is None:
            return True
        end_time = time.perf_counter() + timeout
        for pipe in self.parent_pipes:
            if pipe is None or pipe.closed: return False
            
            remaining_timeout = end_time - time.perf_counter()
            if remaining_timeout < 0: remaining_timeout = 0
            if not pipe.poll(remaining_timeout): return False
        return True

    def _check_spaces(self): 
        self._assert_is_running()
        spaces_to_check = (self.single_observation_space, self.single_action_space)

        for pipe in self.parent_pipes:
            if pipe is not None and not pipe.closed: pipe.send(("_check_spaces", spaces_to_check))
        
        full_ipc_items, successes_for_all = self._collect_responses_from_pipes()
        self._raise_if_errors(successes_for_all)

        results = [item[0] for item in full_ipc_items if item and item[1]] # Payloads from successful calls
        if len(results) != len([p for p in self.parent_pipes if p is not None and not p.closed]): # Check if we got results from all live pipes
            # This might happen if some successes were False
            logger.warning("AsyncVectorEnv._check_spaces: Did not receive valid results from all live workers for space check.")
            # Not necessarily an error if _raise_if_errors didn't raise, but data might be incomplete for asserts below
            # For safety, only proceed if results are complete for live pipes
            if not all(successes_for_all[i] for i,p in enumerate(self.parent_pipes) if p is not None and not p.closed):
                 return # An error was already logged by _raise_if_errors or will be.

        # Filter results to only those that were successful and are valid tuples for zipping
        valid_results_for_zip = [r for r in results if isinstance(r, tuple) and len(r) == 2]
        if not valid_results_for_zip: # If no valid results for zipping (e.g., all workers failed before sending proper tuple)
            if any(successes_for_all): # If some were supposed to be successful
                 logger.warning("AsyncVectorEnv._check_spaces: No valid (obs_match, act_match) tuples received from workers for space check, though some reported success.")
            return # Cannot perform space check

        same_observation_spaces, same_action_spaces = zip(*valid_results_for_zip)

        if not all(same_observation_spaces):
            raise RuntimeError(f"Observation spaces different from {self.single_observation_space}.")
        if not all(same_action_spaces):
            raise RuntimeError(f"Action spaces different from {self.single_action_space}.")

    def _raise_if_errors(self, successes: List[bool]): 
        pid = os.getpid()
        if all(s is True for s in successes):
            return

        num_explicit_errors = successes.count(False)
        
        for i in range(self.num_envs):
            if self.parent_pipes[i] is None and successes[i] is not False:
                successes[i] = False
                num_explicit_errors = successes.count(False) # Recalculate

        if num_explicit_errors <= 0: 
            if not all(s is True for s in successes): 
                logger.warning(f"AsyncVectorEnv._raise_if_errors: Successes list {successes} not all True but no explicit False flags counted.")
            return

        # logger.info(f"[Main PID {pid}] AsyncVectorEnv._raise_if_errors: Processing {num_explicit_errors} error(s) from error_queue. Successes: {successes}") # Optional
        
        last_exctype = RuntimeError 
        last_value = "Unknown error in worker (AsyncVectorEnv._raise_if_errors)"
        errors_processed_from_queue = 0

        for _ in range(num_explicit_errors): 
            try:
                error_data = self.error_queue.get(timeout=0.1) 
                errors_processed_from_queue += 1
                
                worker_index, exctype, value, *tb_opt = error_data 
                tb_str = tb_opt[0] if tb_opt else "No traceback string provided by worker."

                logger.error(f"Received error from Worker-{worker_index}: {exctype.__name__}: {value}")
                if tb_str and "No traceback" not in tb_str : logger.error(f"Worker-{worker_index} Traceback:\n{tb_str}")
                
                if worker_index < len(self.parent_pipes) and self.parent_pipes[worker_index] is not None:
                    # logger.error(f"Shutting down pipe for Worker-{worker_index} due to reported error.") # Optional
                    if not self.parent_pipes[worker_index].closed: self.parent_pipes[worker_index].close()
                    self.parent_pipes[worker_index] = None 
                
                last_exctype = exctype
                last_value = value
            except mp.queues.Empty: 
                logger.warning("AsyncVectorEnv._raise_if_errors: Error queue was empty while expecting errors.")
                break 
            except Exception as e_q:
                logger.error(f"AsyncVectorEnv._raise_if_errors: Exception while getting from error_queue: {e_q}")
                break
        
        if errors_processed_from_queue > 0 :
            # logger.error("Raising the last captured specific exception back to the main process.") # Optional
            raise last_exctype(last_value)
        elif num_explicit_errors > 0: 
            raise RuntimeError(f"One or more workers failed (successes: {successes}), but no specific exception details retrieved from error_queue.")

    def __del__(self):
        if not getattr(self, "closed", True):
            self.close(terminate=True)

    def call_sync(self, method_name: str, indices: Optional[List[int]] = None, **method_kwargs) -> List[Any]:
        self._assert_is_running()
        target_remotes_with_orig_indices = self._get_target_remotes_with_indices(indices)
        
        for original_idx, remote_pipe in target_remotes_with_orig_indices:
            try:
                remote_pipe.send(("_call_sync", (method_name, method_kwargs)))
            except BrokenPipeError: pass 

        full_ipc_items, successes_for_all = self._collect_responses_from_pipes() 
        self._raise_if_errors(successes_for_all) 
        
        results_for_targets = []
        target_original_indices_set = {idx for idx, _ in target_remotes_with_orig_indices}
        for i in range(self.num_envs):
            if i in target_original_indices_set: 
                if i < len(full_ipc_items) and full_ipc_items[i] is not None:
                    results_for_targets.append(full_ipc_items[i][0]) 
                else: 
                    results_for_targets.append(None) 
        return results_for_targets

    def call_sync_arg(
        self, method_name: str, method_arg_name: str, method_arg_list: List[Any], indices: Optional[List[int]] = None
    ) -> List[Any]:
        self._assert_is_running()
        target_remotes_with_orig_indices = self._get_target_remotes_with_indices(indices)

        effective_method_arg_list = method_arg_list
        if indices is not None and len(method_arg_list) == self.num_envs:
            # Filter method_arg_list if indices are provided and method_arg_list is for all envs
            effective_method_arg_list = [method_arg_list[i] for i in indices if i < len(method_arg_list)] # Safety check for i

        if len(effective_method_arg_list) != len(target_remotes_with_orig_indices):
            raise ValueError(f"Length of method_arg_list ({len(effective_method_arg_list)}) must match targeted envs ({len(target_remotes_with_orig_indices)}).")

        for i, (original_idx, remote_pipe) in enumerate(target_remotes_with_orig_indices):
            method_arg = effective_method_arg_list[i] 
            method_kwargs = {method_arg_name: method_arg}
            try:
                remote_pipe.send(("_call_sync", (method_name, method_kwargs)))
            except BrokenPipeError: pass

        full_ipc_items, successes_for_all = self._collect_responses_from_pipes()
        self._raise_if_errors(successes_for_all)
        
        results_for_targets = []
        target_original_indices_set = {idx for idx, _ in target_remotes_with_orig_indices}
        for i in range(self.num_envs): # Iterate all possible original indices
            if i in target_original_indices_set: # If this env was part of the target group
                 # Find its corresponding result in full_ipc_items based on its original index 'i'
                if i < len(full_ipc_items) and full_ipc_items[i] is not None:
                    results_for_targets.append(full_ipc_items[i][0]) # Append payload
                else: # Should have been caught by _raise_if_errors or means pipe died
                    results_for_targets.append(None)
        return results_for_targets


    def _get_target_remotes_with_indices(self, indices: Optional[List[int]] = None) -> List[Tuple[int, Any]]:
        # Returns list of (original_index, pipe_object)
        if indices is None:
            return [(i, pipe) for i, pipe in enumerate(self.parent_pipes) if pipe is not None and not pipe.closed]
        else:
            # Ensure indices are valid and pipes exist
            return [(i, self.parent_pipes[i]) for i in indices if 0 <= i < len(self.parent_pipes) and self.parent_pipes[i] is not None and not self.parent_pipes[i].closed]


    def reset_arg(self, options_list: List[TypingDict[str, Any]], **kwargs) -> Union[np.ndarray, List[TypingDict[str, Any]]]:
        # pid = os.getpid() # Removed for cleanup
        if len(options_list) != self.num_envs: # call_sync_arg now expects arg list to match targets
            raise ValueError(f"Length of options_list ({len(options_list)}) must match num_envs ({self.num_envs}) for reset_arg when indices=None.")

        raw_payloads = self.call_sync_arg("reset", "options", options_list, indices=None) 
        
        obs_payload_list = []
        for i, result_item in enumerate(raw_payloads): 
            if not (isinstance(result_item, tuple) and len(result_item) == 2):
                raise TypeError(f"Expected (observation_payload, info) tuple from worker {i} reset (via _call_sync), got {type(result_item)}")
            obs_payload_from_worker, _ = result_item 
            obs_payload_list.append(obs_payload_from_worker)

        if self.shared_memory:
            pass 
        else: 
            if obs_payload_list: 
                 self.observations = concatenate(self.single_observation_space, obs_payload_list, self.observations)
        
        return deepcopy(self.observations) if self.copy else self.observations

    def reset_one_arg(self, env_ind: int, options: Optional[dict] = None) -> Any:
        # print(f"[Main PID {os.getpid()}] AsyncVectorEnv.reset_one_arg: env_ind={env_ind}, options={options}") # Optional
        results_list = self.call_sync( 
            "reset",
            indices=[env_ind],
            options=options, 
        )
        if not results_list: 
            raise RuntimeError(f"call_sync returned empty list in reset_one_arg for env_ind {env_ind}")
        
        obs, info = results_list[0]
        return obs 

    def render(self, *args, **kwargs):
        return self.call_sync("render", **kwargs)


# --- WORKER FUNCTIONS (with critical logging additions from previous step) ---
# In rpl/utils/gym_utils/async_vector_env.py
# Ensure 'os' and 'traceback' are imported at the top of this file.
# Also ensure 'numpy' (as np) is imported if used by data.shape.

def _worker(index, env_fn_wrapper, pipe, parent_pipe, obs_buffer, error_queue):
    pid = os.getpid()
    func_name = "_worker"
    assert obs_buffer is None
    env = None
    try:
        env_constructor = env_fn_wrapper.fn
        env = env_constructor()
        parent_pipe.close()

        # loop_count = 0 # Removed loop_count for cleaner logs
        while True:
            try:
                command, data = pipe.recv()
                # Removed: print(f"[Worker PID {pid}, ID {index}] {func_name} (Loop {loop_count}): RAW COMMAND RECEIVED ON PIPE: '{command}'")

                if command == "reset":
                    return_info_requested_by_main = data.get("return_info", False)
                    raw_obs_tuple = env.reset(**data) 
                    if not (isinstance(raw_obs_tuple, tuple) and len(raw_obs_tuple) == 2):
                        # This error should be caught by the broader except Exception as e_loop
                        raise TypeError(f"Worker {index} env.reset() did not return (obs,info), got {type(raw_obs_tuple)}")
                    observation, info = raw_obs_tuple
                    payload_to_send = (observation, info) if return_info_requested_by_main else observation
                    pipe.send((payload_to_send, True))

                elif command == "step":
                    observation, reward, terminated, truncated, info = env.step(data)
                    payload = (observation, reward, terminated, truncated, info)
                    pipe.send((payload, True))

                elif command == "seed":
                    # In gymnasium, seeding is done via reset(seed=X)
                    # Store the seed for next reset
                    env._seed = data
                    pipe.send((None, True))
                elif command == "close":
                    pipe.send((None, True))
                    break
                elif command == "_call_sync":
                    method_name, method_kwargs = data
                    function_to_call = getattr(env, method_name)
                    result_from_call = function_to_call(**method_kwargs)
                    pipe.send((result_from_call, True))
                elif command == "_call":
                    name, args_call, kwargs_call = data
                    if name in ["reset", "step", "seed", "close"]:
                        raise ValueError(f"Trying to call reserved method `{name}` with `_call`.")
                    function_to_call = getattr(env, name)
                    result_from_call = function_to_call(*args_call, **kwargs_call) if callable(function_to_call) else function_to_call
                    pipe.send((result_from_call, True))
                elif command == "_setattr":
                    name, value = data
                    setattr(env, name, value)
                    pipe.send((None, True))
                elif command == "_check_spaces":
                    pipe.send(
                        ((data[0] == env.observation_space, data[1] == env.action_space), True,)
                    )
                else:
                    raise RuntimeError(f"Unknown command '{command}' in {func_name} for worker {index}")

            except EOFError:
                break
            except BrokenPipeError:
                break
            except Exception as e_loop:
                tb_loop = traceback.format_exc()
                print(f"[Worker PID {pid}, ID {index}] {func_name}: ERROR in loop - {type(e_loop).__name__}: {e_loop}\n{tb_loop}")
                error_queue.put((index, type(e_loop), e_loop, tb_loop))
                try:
                    if not pipe.closed: pipe.send((None, False))
                except Exception:
                    pass
                break
    except Exception as e_setup:
        tb_setup = traceback.format_exc()
        print(f"[Worker PID {pid}, ID {index}] {func_name}: CRITICAL ERROR setup - {type(e_setup).__name__}: {e_setup}\n{tb_setup}")
        error_queue.put((index, type(e_setup), e_setup, tb_setup))
    finally:
        if env is not None and hasattr(env, 'close') and callable(env.close):
            try:
                env.close()
            except Exception as e_close:
                 print(f"[Worker PID {pid}, ID {index}] {func_name}: Error closing env in finally block - {type(e_close).__name__}: {e_close}")
                 traceback.print_exc()


def _worker_shared_memory(index, env_fn_wrapper, pipe, parent_pipe, obs_buffer, error_queue):
    pid = os.getpid()
    func_name = "_worker_shared_memory"
    assert obs_buffer is not None
    env = None
    worker_observation_space = None
    try:
        env_constructor = env_fn_wrapper.fn
        env = env_constructor()
        worker_observation_space = env.observation_space
        parent_pipe.close()

        while True:
            try:
                command, data = pipe.recv()

                if command == "reset":
                    return_info_requested_by_main = data.get("return_info", False)
                    raw_obs_tuple = env.reset(**data)
                    if not (isinstance(raw_obs_tuple, tuple) and len(raw_obs_tuple) == 2):
                        raise TypeError(f"Worker {index} env.reset() did not return (obs,info), got {type(raw_obs_tuple)}")
                    observation, info = raw_obs_tuple
                    write_to_shared_memory(worker_observation_space, index, observation, obs_buffer)
                    payload_to_send = (None, info) if return_info_requested_by_main else None
                    pipe.send((payload_to_send, True))

                elif command == "step":
                    observation, reward, terminated, truncated, info = env.step(data)
                    write_to_shared_memory(worker_observation_space, index, observation, obs_buffer)
                    payload = (None, reward, terminated, truncated, info)
                    pipe.send((payload, True))

                elif command == "seed":
                    # In gymnasium, seeding is done via reset(seed=X)
                    env._seed = data
                    pipe.send((None, True))
                elif command == "close":
                    pipe.send((None, True))
                    break
                elif command == "_call_sync":
                    method_name, method_kwargs = data
                    function_to_call = getattr(env, method_name)
                    result_from_call = function_to_call(**method_kwargs)
                    if method_name == "reset":
                        if isinstance(result_from_call, tuple) and len(result_from_call) == 2:
                            obs_for_shared_mem, info_for_payload = result_from_call
                            write_to_shared_memory(worker_observation_space, index, obs_for_shared_mem, obs_buffer)
                            payload_to_send_on_pipe = (None, info_for_payload)
                            pipe.send((payload_to_send_on_pipe, True))
                        else:
                            raise TypeError(f"_call_sync for reset in worker {index} did not return (obs,info), got {type(result_from_call)}")
                    else:
                        pipe.send((result_from_call, True))
                elif command == "_call":
                    name, args_call, kwargs_call = data
                    if name in ["reset", "step", "seed", "close"]:
                         raise ValueError(f"Trying to call reserved method `{name}` with `_call`.")
                    function_to_call = getattr(env, name)
                    result_from_call = function_to_call(*args_call, **kwargs_call) if callable(function_to_call) else function_to_call
                    pipe.send((result_from_call, True))
                elif command == "_setattr":
                    name, value = data
                    setattr(env, name, value)
                    pipe.send((None, True))
                elif command == "_check_spaces":
                    pipe.send(
                        ((data[0] == worker_observation_space, data[1] == env.action_space), True)
                    )
                else:
                    raise RuntimeError(f"Unknown command '{command}' in {func_name} for worker {index}")

            except EOFError:
                break
            except BrokenPipeError:
                break
            except Exception as e_loop:
                tb_loop = traceback.format_exc()
                print(f"[Worker PID {pid}, ID {index}] {func_name}: ERROR in loop - {type(e_loop).__name__}: {e_loop}\n{tb_loop}")
                error_queue.put((index, type(e_loop), e_loop, tb_loop))
                try:
                    if not pipe.closed: pipe.send((None, False))
                except Exception:
                    pass
                break
    except Exception as e_setup:
        tb_setup = traceback.format_exc()
        print(f"[Worker PID {pid}, ID {index}] {func_name}: CRITICAL ERROR setup - {type(e_setup).__name__}: {e_setup}\n{tb_setup}")
        error_queue.put((index, type(e_setup), e_setup, tb_setup))
    finally:
        if env is not None and hasattr(env, 'close') and callable(env.close):
            try:
                env.close()
            except Exception as e_close:
                 print(f"[Worker PID {pid}, ID {index}] {func_name}: Error closing env in finally block - {type(e_close).__name__}: {e_close}")
                 traceback.print_exc()