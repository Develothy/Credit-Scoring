"""
백테스팅 리포트 생성 서비스

outcome_logs의 예측값과 실적값을 비교하여
시점별 판별력/정확도/안정성 지표를 산출한다.
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats as scipy_stats
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve

from scoring.config import (
    BACKTEST_AUC_CRITICAL_THRESHOLD,
    BACKTEST_AUC_WARNING_THRESHOLD,
    BACKTEST_OBSERVATION_PERIODS,
    BACKTEST_REPORTS_DIR,
    PSI_THRESHOLDS,
    RISK_GRADE_THRESHOLDS,
)
from scoring.ml.monitoring import calculate_psi

logger = logging.getLogger(__name__)


class BacktestService:
    """백테스팅 리포트 생성 서비스."""

    def generate_report(
        self,
        outcomes_data: List[Dict],
        train_metrics: Dict,
        model_version: str,
        dataset: str,
        train_pd_distribution: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        백테스팅 리포트를 생성한다.

        Args:
            outcomes_data: outcome 레코드 목록
                [{predicted_pd, predicted_grade, actual_default, observation_period}, ...]
            train_metrics: 학습 시점 지표 dict (metrics key)
            model_version: 모델 버전
            dataset: 't1' 또는 't2'
            train_pd_distribution: 학습 데이터의 PD 분포 (PSI 계산용)

        Returns:
            리포트 dict
        """
        logger.info("백테스팅 리포트 생성 시작: model=%s, dataset=%s", model_version, dataset)

        # 시점별 데이터 분리
        data_by_period = {}
        for period in BACKTEST_OBSERVATION_PERIODS:
            period_data = [o for o in outcomes_data if o["observation_period"] == period]
            if period_data:
                data_by_period[period] = period_data

        if not data_by_period:
            raise ValueError("outcome 데이터가 비어있습니다")

        # 전체 샘플 수 (12m 기준)
        sample_count = len(data_by_period.get("12m", data_by_period.get(
            next(iter(data_by_period)))))

        # 시점별 실제 부도율
        default_rate_actual = {}
        for period, data in data_by_period.items():
            defaults = sum(1 for d in data if d["actual_default"])
            default_rate_actual[period] = round(defaults / len(data), 4) if data else 0.0

        # 시점별 지표 계산
        metrics_by_period = {}
        for period, data in data_by_period.items():
            predicted_pd = np.array([d["predicted_pd"] for d in data])
            actual_default = np.array([int(d["actual_default"]) for d in data])
            metrics_by_period[period] = self._calculate_period_metrics(
                predicted_pd, actual_default, train_pd_distribution,
            )

        # 등급별 분석 (12m 기준, 없으면 마지막 기간)
        analysis_period = "12m" if "12m" in data_by_period else list(data_by_period.keys())[-1]
        analysis_data = data_by_period[analysis_period]
        grade_analysis = self._analyze_by_grade(
            np.array([d["predicted_pd"] for d in analysis_data]),
            np.array([d["predicted_grade"] for d in analysis_data]),
            np.array([int(d["actual_default"]) for d in analysis_data]),
        )

        # 학습 대비 변화율 계산
        performance_change = self._calculate_performance_change(
            metrics_by_period, train_metrics,
        )

        # 종합 판정
        verdict, verdict_details, alerts = self._determine_verdict(
            metrics_by_period, train_metrics,
        )

        # 리포트 조립
        now = datetime.now(timezone.utc)
        report = {
            "report_id": f"BT_{model_version}_{dataset}_{now.strftime('%Y%m%d')}",
            "model_version": model_version,
            "dataset": dataset,
            "generated_at": now.isoformat(timespec="seconds"),
            "sample_count": sample_count,
            "default_rate_actual": default_rate_actual,
            "metrics_by_period": metrics_by_period,
            "grade_analysis": grade_analysis,
            "performance_change": performance_change,
            "verdict": verdict,
            "verdict_details": verdict_details,
            "alerts": alerts,
        }

        logger.info("백테스팅 리포트 생성 완료: verdict=%s", verdict)
        return report

    def _calculate_period_metrics(
        self,
        predicted_pd: np.ndarray,
        actual_default: np.ndarray,
        train_pd_distribution: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """
        단일 관측 기간의 지표를 계산한다.

        Returns:
            {auc, ks_statistic, gini_coefficient, brier_score, psi}
        """
        metrics = {}

        # 부도/비부도가 모두 존재하는지 확인
        unique_labels = np.unique(actual_default)
        if len(unique_labels) < 2:
            logger.warning("단일 클래스만 존재하여 AUC/KS/Gini 계산 불가")
            metrics["auc"] = 0.5
            metrics["ks_statistic"] = 0.0
            metrics["gini_coefficient"] = 0.0
        else:
            # AUC
            auc = roc_auc_score(actual_default, predicted_pd)
            metrics["auc"] = round(float(auc), 4)

            # KS 통계량
            fpr, tpr, _ = roc_curve(actual_default, predicted_pd)
            ks = np.max(tpr - fpr) * 100
            metrics["ks_statistic"] = round(float(ks), 2)

            # Gini 계수
            metrics["gini_coefficient"] = round(2 * auc - 1, 4)

        # Brier Score
        brier = brier_score_loss(actual_default, predicted_pd)
        metrics["brier_score"] = round(float(brier), 4)

        # PSI
        if train_pd_distribution is not None and len(train_pd_distribution) > 0:
            try:
                psi = calculate_psi(train_pd_distribution, predicted_pd)
                metrics["psi"] = round(float(psi), 4)
            except Exception as e:
                logger.warning("PSI 계산 실패: %s", e)
                metrics["psi"] = 0.0
        else:
            metrics["psi"] = 0.0

        return metrics

    def _analyze_by_grade(
        self,
        predicted_pd: np.ndarray,
        predicted_grade: np.ndarray,
        actual_default: np.ndarray,
    ) -> Dict[str, Dict]:
        """등급별 실제 부도율 vs 예측 PD 평균을 산출한다."""
        grade_names = [g[2] for g in RISK_GRADE_THRESHOLDS]
        analysis = {}

        for grade in grade_names:
            mask = predicted_grade == grade
            count = int(mask.sum())
            if count == 0:
                continue

            analysis[grade] = {
                "count": count,
                "predicted_pd_mean": round(float(predicted_pd[mask].mean()), 4),
                "actual_default_rate": round(float(actual_default[mask].mean()), 4),
            }

        return analysis

    def _calculate_performance_change(
        self,
        metrics_by_period: Dict,
        train_metrics: Dict,
    ) -> Dict[str, float]:
        """학습 대비 변화율을 계산한다."""
        change = {}

        # 12m 기준, 없으면 마지막 기간
        period = "12m" if "12m" in metrics_by_period else list(metrics_by_period.keys())[-1]
        bt_metrics = metrics_by_period[period]

        train_auc = train_metrics.get("validation_auc", train_metrics.get("auc", 0))
        if train_auc > 0:
            change["auc_change_pct"] = round(
                (bt_metrics.get("auc", 0) - train_auc) / train_auc * 100, 2
            )

        train_ks = train_metrics.get("ks_statistic", 0)
        if train_ks > 0:
            change["ks_change_pct"] = round(
                (bt_metrics.get("ks_statistic", 0) - train_ks) / train_ks * 100, 2
            )

        train_gini = train_metrics.get("gini_coefficient", 0)
        if train_gini > 0:
            change["gini_change_pct"] = round(
                (bt_metrics.get("gini_coefficient", 0) - train_gini) / train_gini * 100, 2
            )

        train_brier = train_metrics.get("brier_score", 0)
        if train_brier > 0:
            change["brier_change_pct"] = round(
                (bt_metrics.get("brier_score", 0) - train_brier) / train_brier * 100, 2
            )

        return change

    def _determine_verdict(
        self,
        metrics_by_period: Dict,
        train_metrics: Dict,
    ) -> Tuple[str, str, List[str]]:
        """
        종합 판정을 결정한다.

        Returns:
            (verdict, verdict_details, alerts)
            verdict: 'normal' | 'warning' | 'retrain_recommended'
        """
        alerts = []
        verdict = "normal"

        # 12m 기준, 없으면 마지막 기간
        period = "12m" if "12m" in metrics_by_period else list(metrics_by_period.keys())[-1]
        bt_metrics = metrics_by_period[period]

        # AUC 하락 검사
        train_auc = train_metrics.get("validation_auc", train_metrics.get("auc", 0))
        bt_auc = bt_metrics.get("auc", 0)
        auc_drop = train_auc - bt_auc

        if auc_drop >= BACKTEST_AUC_CRITICAL_THRESHOLD:
            verdict = "retrain_recommended"
            detail = f"AUC 하락 {auc_drop:.4f}: 재학습 권고 기준({BACKTEST_AUC_CRITICAL_THRESHOLD}) 초과"
            alerts.append(detail)
        elif auc_drop >= BACKTEST_AUC_WARNING_THRESHOLD:
            verdict = "warning"
            detail = f"AUC 하락 {auc_drop:.4f}: 주의 기준({BACKTEST_AUC_WARNING_THRESHOLD}) 초과"
            alerts.append(detail)

        # PSI 검사
        psi = bt_metrics.get("psi", 0)
        if psi >= PSI_THRESHOLDS["warning"]:
            if verdict != "retrain_recommended":
                verdict = "retrain_recommended"
            alerts.append(f"PSI {psi:.4f}: 재구축 검토 기준({PSI_THRESHOLDS['warning']}) 초과")
        elif psi >= PSI_THRESHOLDS["stable"]:
            if verdict == "normal":
                verdict = "warning"
            alerts.append(f"PSI {psi:.4f}: 주의 기준({PSI_THRESHOLDS['stable']}) 초과")

        # 판정 상세
        if verdict == "normal":
            verdict_details = f"AUC 하락 {auc_drop:.4f}, PSI {psi:.4f}: 정상 범위 내"
        elif verdict == "warning":
            verdict_details = "; ".join(alerts)
        else:
            verdict_details = "; ".join(alerts)

        return verdict, verdict_details, alerts

    def save_report(self, report: Dict, output_dir: Optional[str] = None) -> Path:
        """리포트를 JSON 파일로 저장한다."""
        if output_dir is None:
            output_dir = str(BACKTEST_REPORTS_DIR)

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        filename = f"report_{report['model_version']}_{report['dataset']}_{datetime.now().strftime('%Y%m%d')}.json"
        filepath = output_path / filename

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2, default=str)

        logger.info("리포트 저장: %s", filepath)
        return filepath

    def print_summary(self, report: Dict) -> None:
        """리포트 요약을 콘솔에 출력한다."""
        print("\n" + "=" * 70)
        print(f"  백테스팅 리포트: {report['report_id']}")
        print("=" * 70)
        print(f"  모델 버전    : {report['model_version']}")
        print(f"  데이터셋     : {report['dataset']}")
        print(f"  생성일시     : {report['generated_at']}")
        print(f"  샘플 수      : {report['sample_count']}")
        print()

        print("  [시점별 실제 부도율]")
        for period, rate in report.get("default_rate_actual", {}).items():
            print(f"    {period}: {rate:.4f}")
        print()

        print("  [시점별 지표]")
        for period, metrics in report.get("metrics_by_period", {}).items():
            print(f"    {period}:")
            for k, v in metrics.items():
                print(f"      {k}: {v}")
        print()

        print("  [등급별 분석]")
        for grade, info in report.get("grade_analysis", {}).items():
            print(f"    {grade}: count={info['count']}, "
                  f"predicted_pd={info['predicted_pd_mean']:.4f}, "
                  f"actual_default={info['actual_default_rate']:.4f}")
        print()

        print("  [학습 대비 변화율]")
        for k, v in report.get("performance_change", {}).items():
            print(f"    {k}: {v:+.2f}%")
        print()

        verdict = report.get("verdict", "unknown")
        verdict_icon = {"normal": "[OK]", "warning": "[WARNING]", "retrain_recommended": "[CRITICAL]"}.get(verdict, "")
        print(f"  [판정] {verdict_icon} {verdict}")
        print(f"  {report.get('verdict_details', '')}")

        if report.get("alerts"):
            print()
            for alert in report["alerts"]:
                print(f"  ! {alert}")

        print("=" * 70 + "\n")
