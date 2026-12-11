"""
건축물 실내공기질 예측관리 시스템 - SAC(Soft Actor-Critic) & 질량보존 시뮬레이터
학번: 26110007 | 이름: 박경희 (SEOULTECH 건축기계설비공학과)
"""

import math
import urllib.request
import json
import numpy as np


def fetch_hourly_outdoor_pm25(service_key: str = "") -> list[float]:
    """
    1) 공공데이터포털(에어코리아) 인증키가 있으면 시간대별 측정소 데이터를 조회하고,
    2) 인증키가 없으면 무인증 Open-Meteo 서울 시간대별 대기질 API를 호출합니다.
    """
    if service_key:
        url = (
            "http://apis.data.go.kr/B552584/ArpltnInforInqireSvc/getMsrstnAcctoRltmMesureDnsty"
            f"?serviceKey={service_key}&returnType=json&numOfRows=24&pageNo=1&stationName=종로구&dataTerm=DAILY&ver=1.3"
        )
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
                items = payload["response"]["body"]["items"]
                return [float(it["pm25Value"]) for it in reversed(items) if it.get("pm25Value", "-").isdigit()]
        except Exception:
            pass

    # 무인증 Open-Meteo 서울(37.5665, 126.9780) 시간대별 PM2.5 API
    om_url = (
        "https://air-quality-api.open-meteo.com/v1/air-quality"
        "?latitude=37.5665&longitude=126.9780&hourly=pm2_5&timezone=Asia%2FSeoul&forecast_days=1"
    )
    try:
        with urllib.request.urlopen(om_url, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return [float(v) if v is not None else 35.0 for v in data["hourly"]["pm2_5"][:24]]
    except Exception:
        # 오프라인 폴백 프로파일
        return [28, 26, 25, 24, 25, 29, 36, 48, 56, 52, 45, 41, 39, 38, 40, 43, 49, 58, 62, 54, 46, 39, 34, 30]


class VirtualBuildingIAQEnv:
    """실내 센서가 없는 환경에서 질량보존 방정식 기반으로 실내 공기질을 모사하는 가상 환경"""

    def __init__(self, volume: float = 600.0, q_in: float = 1800.0, q_out: float = 1650.0, k: float = 0.25):
        self.V = volume
        self.q_in_rated = q_in
        self.q_out_rated = q_out
        self.k = k
        self.hourly_cout = fetch_hourly_outdoor_pm25()
        self.reset()

    def reset(self):
        self.step_idx = 0
        self.c_true = 24.0
        self.c_prev_obs = 23.5
        self.hz = 32.0
        return self._get_state()

    def _get_state(self):
        hour = (self.step_idx // 6) % 24
        c_out = self.hourly_cout[hour]
        c1_obs = max(2.0, self.c_true + np.random.normal(0.0, 2.5))
        return np.array([c1_obs, self.c_prev_obs, c_out, self.hz / 60.0], dtype=np.float32)

    def step(self, w1: float):
        w1 = float(np.clip(w1, 0.1, 0.9))
        w2 = 1.0 - w1

        hour = (self.step_idx // 6) % 24
        c_out = self.hourly_cout[hour]
        c1_obs = max(2.0, self.c_true + np.random.normal(0.0, 2.5))

        # 1단계: SAC 가중치 적용 내부 농도 보정
        c_in = w1 * c1_obs + w2 * self.c_prev_obs

        # 2단계: 질량보존식 변화율 예측
        flow_ratio = self.hz / 60.0
        dc_dt = ((self.q_in_rated * flow_ratio) / self.V) * c_out - ((self.q_out_rated * flow_ratio) / self.V) * c_in - self.k * c_in

        # 3단계: 인버터 비례 연속 제어 (30Hz ~ 60Hz)
        if dc_dt > 100:
            self.hz = 60.0
        elif dc_dt > 50:
            self.hz = 45.0 + ((dc_dt - 50.0) / 50.0) * 15.0
        elif dc_dt > 20:
            self.hz = 37.5 + ((dc_dt - 20.0) / 30.0) * 7.5
        else:
            self.hz = min(37.5, max(30.0, 30.0 + 0.15 * abs(dc_dt)))

        # 다음 물리 스텝 전이 (dt = 10분 = 1/6시간)
        dt = 1.0 / 6.0
        occ_gen = 3200.0 if 9 <= hour <= 18 else 600.0
        new_ratio = self.hz / 60.0
        true_dcdt = ((self.q_in_rated * new_ratio) / self.V) * c_out - ((self.q_out_rated * new_ratio) / self.V) * self.c_true - self.k * self.c_true + (occ_gen / self.V)
        self.c_true = max(4.0, self.c_true + true_dcdt * dt)

        # 보상 함수: 노이즈 추정 정확도 + 기준치(35) 이내 쾌적성 + 팬 소비전력(N^3 비례) 절감
        est_error = abs(c_in - self.c_true)
        iaq_penalty = max(0.0, self.c_true - 35.0) * 0.45
        power_penalty = 1.2 * (new_ratio ** 3)
        reward = 2.5 - 0.25 * est_error - iaq_penalty - power_penalty

        self.c_prev_obs = c_in
        self.step_idx += 1
        done = self.step_idx >= 144  # 24시간(144스텝) 1에피소드
        return self._get_state(), reward, done, {"c_in": c_in, "dc_dt": dc_dt, "hz": self.hz, "w1": w1, "w2": w2}


class SimpleSACAgent:
    """가중치 w1, w2 최적화를 위한 경량 Soft Actor-Critic 에이전트"""

    def __init__(self, state_dim: int = 4, alpha: float = 0.2, lr: float = 0.01):
        self.W_actor = np.zeros(state_dim, dtype=np.float32)
        self.b_actor = 0.4
        self.log_std = -1.0
        self.alpha = alpha
        self.lr = lr
        self.baseline = 0.0

    def select_action(self, state: np.ndarray) -> tuple[float, float]:
        norm_s = state / np.array([50.0, 50.0, 60.0, 1.0], dtype=np.float32)
        mu = float(np.dot(self.W_actor, norm_s) + self.b_actor)
        std = math.exp(self.log_std)
        z = mu + std * np.random.normal()
        w1 = 1.0 / (1.0 + math.exp(-z))
        return w1, z

    def update(self, state: np.ndarray, z: float, reward: float):
        norm_s = state / np.array([50.0, 50.0, 60.0, 1.0], dtype=np.float32)
        mu = float(np.dot(self.W_actor, norm_s) + self.b_actor)
        std = math.exp(self.log_std)
        entropy_term = self.alpha * (-math.log(std + 1e-6))
        target = reward + 0.1 * entropy_term
        adv = target - self.baseline
        self.baseline = 0.95 * self.baseline + 0.05 * target

        grad = adv * (z - mu) / (std ** 2 + 1e-6)
        self.W_actor += self.lr * np.clip(grad, -2.0, 2.0) * norm_s
        self.b_actor += self.lr * np.clip(grad, -2.0, 2.0)


if __name__ == "__main__":
    env = VirtualBuildingIAQEnv()
    agent = SimpleSACAgent()

    for ep in range(1, 21):
        s = env.reset()
        ep_reward = 0.0
        w1_hist = []
        while True:
            w1, z = agent.select_action(s)
            ns, r, done, info = env.step(w1)
            agent.update(s, z, r)
            s = ns
            ep_reward += r
            w1_hist.append(info["w1"])
            if done:
                break
        print(f"[Episode {ep:02d}] 누적보상: {ep_reward:6.2f} | 평균 가중치 w1={np.mean(w1_hist):.3f}, w2={1-np.mean(w1_hist):.3f}")